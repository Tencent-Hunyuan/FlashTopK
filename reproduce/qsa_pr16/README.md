# QSA prefill measurements for [FlashTopK #16](https://github.com/Tencent-Hunyuan/FlashTopK/pull/16)

[PR head](https://github.com/Tencent-Hunyuan/FlashTopK/commit/cdb6cc07c5cbd59d9193e7850f39f0740d1b8feb) · [Hopper candidate](https://github.com/xuqianmamba/FlashTopK/commit/be286eb95af2b3a8f32607a5dccfcc3a43f9fda2) · [Separate SM100 launch guard](https://github.com/xuqianmamba/FlashTopK/commit/ff8686bc84aa48f91162bd19f0162dd3aed4478d)

## H20-3e request latency

With 8K prefill chunks, the candidate saved 71 ms at 64K and 170 ms at 96K relative to the unmodified PR. At 8K and 32K the difference from the PR was below 1 ms. The candidate dispatches to the new path for SM90 QSA with pruning off, k = 512, at least 1,024 query rows, 8,193–32,768 compressed keys and sufficient workspace. With 4:1 compression, a 192K request also traverses chunks in that range.

Median wall time in milliseconds. Savings are 100 × (1 − candidate median / baseline median). K means 1,024 tokens.

| Input | Native | PR head | Candidate | Saved vs native | Saved vs PR |
|---:|---:|---:|---:|---:|---:|
| 8K | 553.90 | 551.96 | 551.39 | 0.45% | 0.10% |
| 32K | 2249.83 | 2223.47 | 2222.58 | 1.21% | 0.04% |
| 64K | 4564.87 | 4572.80 | 4501.95 | 1.38% | 1.55% |
| 96K | 6936.19 | 6980.23 | 6810.50 | 1.81% | 2.43% |
| 128K | 9356.13 | 9428.16 | 9149.48 | 2.21% | 2.96% |
| 192K | 14381.54 | 14426.06 | 14140.58 | 1.68% | 1.98% |

### Method

- Two H20-3e GPUs, Qwen3.8-Flash-Next-FP8, TP2/EP2, a local SGLang 0.5.23 build, PyTorch 2.14.1+cu130, CUTLASS DSL 4.8.0, FA3, BF16 KV, FP8 E4M3 QSA. CUDA graphs, prefix caching and speculative decoding disabled. One active request.
- One server switched implementation between completed requests at `QSAIndexer.select_prefill_tokens`. Native used the runtime's TileLang and fast_topk path. Both FlashTopK variants used 4 heads of dimension 128, no weights or scales, pruning off, block top-k 512, score divisor sqrt(128), and chunk size 8192. All retained the same paged gather, index expansion to 2048 tokens, sparse attention and remaining model work. Both ranks recorded 12 selector calls per chunk and zero cached tokens.
- Use prefixes of a single list made with Python `random.Random(731)` and 196608 draws from `randrange(1000, 20000)`. Send the IDs to loopback `POST /generate`, non-streaming, greedy, one output token, ignore EOS, return top-5 logprobs with `logprob_start_len=-1`. Measure from the HTTP call with the body already encoded until the complete response arrives. This excludes tokenization and does not estimate streaming TTFT, concurrent throughput or task quality.
- Warm each implementation once per length. Run three rounds in ABC, BCA, CAB order, reversing the length sweep for the middle round. A is native, B is the PR head and C is the Hopper candidate. Filter [request records](h20_requests.csv) to `phase=measure` and take the median of `wall_ms` by input length and selector. The 18 warmups are included separately. Three samples per cell cannot establish tail latency.

### Correctness and operator timing

PR head and Hopper candidate matched on output ID and top-5 IDs with logprobs in 18/18 paired requests. Native produced IDs 82, 82, 198 at 128K. Both FlashTopK variants returned 198 in all three rounds. This leaves native equivalence and downstream quality open.

Ordered indices matched the PR for all 796,670 synthetic FP8/BF16 rows and 131,072 replayed layer-3 FP8 rows. The latter also matched a stable sort of the SM90 dense scores. Comparing the worst retained score with the FP32 k-th score at a relative tolerance of 5e-4 gave zero out-of-tolerance rows for the candidate. At 1e-5, the candidate had 25,319 such rows and native had 25,307. These are distinct checks. The Hopper test run had 241 passes and four SM100-specific skips.

[Layer-3 replay](h20_selector.csv) measures selection and expansion for **one** 8,192-row chunk at each context length. It excludes projection and gather. Medians use 18 interleaved CUDA-event measurements after three warmups and a 256 MiB cache flush before each measurement. At 64K this went from 3.390 to 1.599 ms, and at 96K from 4.208 to 2.071 ms.

## SM100 checks on L20A, 152 SMs

No B200 was measured here. These are synthetic selector checks only.

The original PR and Hopper candidate passed their respective suites (216 passed / 3 skipped and 226 passed / 19 skipped). A separate FP8 1M-token, 16K-row case produced an invalid global write in the dense SM100 scan with **both** implementations under Compute Sanitizer. At 4,093 sampled keys and 64 rows per tile the schedule expands 256 tiles to 568 x-blocks on 152 SMs, while the dense mapping assigns one reversed tile per x-block. The separate guard keeps grid.x at 256 and retains uniform grid.y splitting. Both guarded variants reported zero memcheck errors on that case and matched output hashes. Two focused launch tests passed.

[Paired measurements](l20a_selector.csv) apply the **same guard on both sides**. Base is the PR plus the guard alone. Patched adds the Hopper changes, including the shared dense selection helper. For each of 80 non-full-prefill FP8/BF16 cases, use peaked synthetic inputs with seed 731, pruning off and a 65,536-row selector chunk. Alternate AB/BA for 32 timed pairs per mode with a 256 MiB flush before each call. Repeat with reversed case and implementation order. Each CSV delta is 100 × (patched median / base median − 1), so positive means slower.

| Mode | Forward geometric mean delta | Reverse geometric mean delta |
|---|---:|---:|
| Eager | +0.12% | −0.33% |
| CUDA graph | −0.06% | +0.16% |

Outputs matched across 446,678 rows per pass, including graph replay. Five shape/mode combinations were over 1% slower in both passes. For example, FP8 256K × 256 eager was +1.85% and +2.01%. These comparisons do not establish a blanket performance pass.

The paired sweep hit an illegal access entering 128K full prefill. Isolated guarded runs of that shape passed memcheck. The table excludes full prefill.

### Full-prefill recovery follow-up

The first guard covered `_qsa_scan_sm100`. The whole-call loop in `Recovery.run` invokes the compiled scan directly, even when triage gives it empty windows. The dense kernel reads row bounds using `tile = num_tiles - 1 - blockIdx.x`, so extra x-blocks can read negative row indices. The [follow-up fix](https://github.com/xuqianmamba/FlashTopK/commit/51a96f7852d79b7359fb4dd28d6cdbbf5626a152) moves the dense restriction into the shared scheduler. This skips the hybrid tail search for dense scans and retains uniform KV splits on grid.y.

The values below come from host dispatch with PyTorch meta tensors and simulated SM counts. Each row describes one full recovery batch within a 65,536-row selector chunk, with 4:1 compression and 64 query rows per tile.

| Input | Rows per batch | Old grid.x (148 SMs) | Old grid.x (152 SMs) | Fixed grid.x (both) |
|---:|---:|---:|---:|---:|
| 128K | 16,384 | 580 | 568 | 256 |
| 192K | 10,880 | 280 | 296 | 170 |

Run `python -m pytest -q tests/test_qsa_schedule.py` from the repository root. All eight combinations of length, SM count and FP8/BF16 failed on the first guard and passed after the fix. The test also checks sparse scheduling and the 256-row remainder at 192K. Both SM100 commits (`ff8686b` followed by `51a96f7`) applied cleanly to the merged tree without the Hopper changes and passed the same tests.

I also replayed the 80 non-full-prefill shapes above and 12 full-prefill cases (FP8 and BF16 at 128K, 192K, 256K, 512K, 768K and 1M) through host dispatch for each SM count. Of 5,520 dense launches, 104 had excess x-blocks before the change and zero did after it. All 296 sparse launch schedules stayed identical. The H20 suite finished with 249 passes, including the eight host tests, and six SM100 hardware skips.

**Hardware validation pending.** The launch mismatch is reproducible on the host. Confirming whether it caused the paired CUDA error still requires a full-prefill rerun under Compute Sanitizer on SM100. No SM100 timings above include the recovery fix.
