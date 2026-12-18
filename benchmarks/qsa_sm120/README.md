# Paged block selection for SM120 (experimental benchmark)

This example explores the [block-level and paged-KV roadmap](../../README.md#roadmap) on a four-query verification workload. It has its own entry point. Existing FlashTopK imports, device dispatch, planning and wheels are unchanged.

## Run

Tested with a single RTX PRO 5000 72 GB Blackwell (SM120), PyTorch 2.14.1+cu130, CUDA Toolkit 13.0 and a Linux host. The scripts use PyTorch's BF16 bmm with FP32 output. Build with NVCC and its bundled CUB. Use an idle GPU. Run in this directory.

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler=-fPIC --shared qsa_sm120.cu -o libqsa_sm120.so
python check_qsa.py
python check_fp32.py
python bench_qsa.py --output hot.json
python bench_qsa.py --rotate --lengths 8 16 32 64 128 256 --output rot.json
python bench_qsa.py --stress --lengths 8 32 128 256 --batches 1 --rounds 5 --output stress.json
```

## Contract

`qsa_sm120.run(q, kv, pages, ks, ke)` returns int32 logical block IDs of shape [4B, 512]. Use contiguous tensors on a single SM120 device. The call uses the current CUDA stream. The example assumes inference with no gradient tracking.

| Input | Shape | Type | Meaning |
| --- | --- | --- | --- |
| q | [B, 4, 4, 128] | BF16 | Four verify queries per request, four heads each |
| kv | [P, 16, 128] | BF16 | One indexer key per compressed block, 16 keys per physical page |
| pages | [B, L] | int32 | Logical to physical page mapping, shared by the four queries |
| ks, ke | [4B] each | int32 | Half-open logical block windows, per query |

Each score is the sum of the four positive parts of the BF16 query/key dot products, scaled by 1/sqrt(128). The device accumulates in FP32 and reduces heads as (0+1)+(2+3). Sort by descending score and ascending logical block ID, including ties at the cutoff. Pad short rows with -1.

The caller supplies 1 to 4,096 logical pages per request and 1 to 256 requests. For each row, require 0 <= ks <= ke <= 16L. Every active page must reference a valid physical page. Page padding outside active windows can use -1. Inputs and intermediates must be finite. No host synchronization is used to validate device data.

## Algorithm

1. Four warps share query tiles. Each warp directly reads one mapped K page with asynchronous copies. BF16 Tensor Core instructions score the 16 keys against 16 query heads. Masked positions receive negative infinity.
2. For widths above 1,024, the parallel path also builds a monotonic 256-bin per-row histogram while scoring. Multiple CTAs collect keys in or above the threshold bin. The order of arrival is immaterial.
3. Sort at most 1,024 packed keys per row using a CUB block merge sort. The key combines the full nonnegative FP32 bits and the logical ID. If a coarse bucket overfills the buffer, revisit all scores in the row and refine the cutoff one byte at a time. This exact recovery uses no sampling. For shorter widths, sort directly.

The implementation materializes FP32 logits (4B × 16L elements) and, on the parallel path, a 260-int histogram and 1,024 64-bit candidates per row. It fuses scoring with histogram construction. Collection and final sorting remain separate launches. It does not implement adaptive pruning, a general Selector API, 32-head weighted scores, FP8, arbitrary top-k, or torch.compile registration.

## How to read the experiment

Input lengths are given in multiples of 1,024 original tokens. At compression 4 the four row lengths are [N-1, N-1, N-1, N] for N = tokens/4. Every batch has B requests. K pages are disjoint and randomly permuted. Default synthetic inputs use independent normal draws. Stress inputs intentionally overfill a single coarse bucket.

| Field | GPU scope |
| --- | --- |
| score | Direct paged scores alone, without histogram or selection |
| stable | Same paged scores followed by PyTorch stable descending sort, slicing, ID conversion and padding |
| serial | Same paged scores followed by one CTA per row for filtering and sorting |
| gather | Materialize pages with torch.index_select, then run the parallel selector with an identity map |
| qsa | Direct paged scoring and parallel selection, including histogram reset, collection and recovery as applicable |

The serial and qsa variants share the short-row implementation. At 2 Ki tokens all keys fit; a real serving engine may skip selection. The gather ablation only quantifies the chosen copy strategy. Each measurement uses CUDA events, graph replay and a rotating method order. Times are medians of per-round means, in microseconds per batch. Each default round times at least 128 calls. Rotation cycles through at least 128 MiB of distinct K pages, with no claim about hardware cache misses. The scripts check all three selectors against a stable sort before timing. The numbers exclude input construction, graph capture, compression, projections and downstream attention.

The comparison uses local reference implementations. The mainline selector at the tested revision takes contiguous 32-head indexers on different architectures. There is no mainline-versus-prototype performance claim.
