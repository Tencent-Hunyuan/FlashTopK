# QSA prefill measurements for [FlashTopK #16](https://github.com/Tencent-Hunyuan/FlashTopK/pull/16)

[PR head](https://github.com/Tencent-Hunyuan/FlashTopK/commit/cdb6cc07c5cbd59d9193e7850f39f0740d1b8feb) · [Tested candidate](https://github.com/xuqianmamba/FlashTopK/commit/a210b64f3e67a9e5ff2fcba9bcc5dcd0b43273fa) · [Previous measurements](https://github.com/xuqianmamba/FlashTopK/tree/be7b0a8e8e11f6d0bd9c75e16c9b975a2092f7cd/reproduce/qsa_pr16)

## H20-3e request latency

With 8K prefill chunks, the candidate saved 70 ms at 64K and 165 ms at 96K relative to the unmodified PR. At 8K and 32K the differences from the PR were smaller than the observed run-to-run ranges. The candidate dispatches to the new path for SM90 QSA with pruning off, k = 512, at least 1,024 query rows, 8,193–32,768 compressed keys and sufficient workspace. With 4:1 compression, a 192K request also traverses chunks in that range.

Median wall time in milliseconds. Savings are 100 × (1 − candidate median / baseline median). K means 1,024 tokens.

| Input | Native | PR head | Candidate | Saved vs native | Saved vs PR |
|---:|---:|---:|---:|---:|---:|
| 8K | 553.99 | 551.89 | 551.76 | 0.40% | 0.02% |
| 32K | 2250.55 | 2224.28 | 2223.09 | 1.22% | 0.05% |
| 64K | 4565.10 | 4575.94 | 4505.88 | 1.30% | 1.53% |
| 96K | 6939.85 | 6979.27 | 6814.73 | 1.80% | 2.36% |
| 128K | 9358.72 | 9430.49 | 9154.30 | 2.18% | 2.93% |
| 192K | 14392.40 | 14428.42 | 14151.08 | 1.68% | 1.92% |

### Method

- Two H20-3e GPUs, Qwen3.8-Flash-Next-FP8, TP2/EP2, a local SGLang 0.5.23 build, PyTorch 2.14.1+cu130, CUTLASS DSL 4.8.0, FA3, BF16 KV, FP8 E4M3 QSA. CUDA graphs, prefix caching and speculative decoding disabled. One active request.
- One server switched implementation between completed requests at `QSAIndexer.select_prefill_tokens`. Native used the runtime's TileLang and fast_topk path. Both FlashTopK variants used 4 heads of dimension 128, no weights or scales, pruning off, block top-k 512, score divisor sqrt(128), and chunk size 8192. All retained the same paged gather, index expansion to 2048 tokens, sparse attention and remaining model work. Both ranks recorded 12 selector calls per chunk and zero cached tokens.
- Use prefixes of a single list made with Python `random.Random(731)` and 196608 draws from `randrange(1000, 20000)`. Send the IDs to loopback `POST /generate`, non-streaming, greedy, one output token, ignore EOS, return top-5 logprobs with `logprob_start_len=-1`. Measure from the HTTP call with the body already encoded until the complete response arrives. This excludes tokenization and does not estimate streaming TTFT, concurrent throughput or task quality.
- Warm each implementation once per length. Run three rounds in ABC, BCA, CAB order, reversing the length sweep for the middle round. A is native, B is the PR head and C is the tested candidate. Filter [request records](h20_requests.csv) to `phase=measure` and take the median of `wall_ms` by input length and selector. The 18 warmups are included separately. Three samples per cell cannot establish tail latency.

### Correctness and operator timing

The PR and candidate matched on the generated token and the top five token IDs and log probabilities in all 18 timed pairs. Native matched the candidate's generated token in 16 of 18 pairs. Its three tokens at 128K were 198, 198, 82 and at 192K were 197, 197, 220. Both FlashTopK variants consistently returned 198 and 197 respectively. This experiment does not establish downstream quality.

The candidate matched the PR's ordered indices across 796,670 synthetic FP8/BF16 rows and 131,072 layer-3 FP8 rows. All replayed rows also matched a stable sort of the dense SM90 scores. Comparing the worst retained score to the FP32 k-th score, zero candidate rows and one native row exceeded a relative tolerance of 5e-4. At 1e-5 both exceeded the tolerance on 25,319 rows. The H20 suite passed 253 tests and skipped eight SM100 tests.

[Layer-3 replay](h20_selector.csv) measures selection and expansion for **one** 8,192-row chunk at each context length. It excludes projection and gather. Medians use 18 interleaved CUDA-event measurements after three warmups and a 256 MiB cache flush before each measurement. At 64K this went from 3.389 to 1.598 ms, and at 96K from 4.204 to 2.075 ms. A separate Nsight Systems capture of the 64K chunk counted 14 kernel launches for the PR and nine for the candidate.

## SM100 regression on L20A (152 SMs)

**B200 was not tested.** The L20A results cover the selector with synthetic inputs. The end-to-end results above are from H20 only.

### Dense launch correctness

Compute Sanitizer originally reported a global write outside the dense SM100 scan on FP8 1M × 16K with both the PR and the Hopper candidate. The dense scan maps each x-block to `num_tiles - 1 - blockIdx.x`. Only the sparse scan can remap extra tail blocks. The [first guard](https://github.com/xuqianmamba/FlashTopK/commit/ff8686bc84aa48f91162bd19f0162dd3aed4478d) fixed regular dense scans. A paired sweep then failed entering 128K full prefill.

The [recovery fix](https://github.com/xuqianmamba/FlashTopK/commit/51a96f7852d79b7359fb4dd28d6cdbbf5626a152) also covers `Recovery.run`, which invokes the compiled scan directly. It keeps uniform KV splits on grid.y. For 4:1 compression and 65,536-row selector chunks, a full recovery batch at 128K now launches 256 x-blocks instead of 568. At 192K it launches 170 instead of 296. The earlier failure did not recur.

Compute Sanitizer memcheck reported zero errors in a paired run of FP8 1M × 16K followed by 128K and 192K full prefill for FP8 and BF16. The suite passed 242 tests with 19 skips. This includes forced whole-call recovery at both widths with a ragged 1,025-row tail, checking every score and ordered index.

### Performance and controls

Baseline A is the merged PR with both SM100 fixes. Candidate B adds the Hopper optimizations and specializes the streaming histogram only for tiled SM90 QSA. For both `write_scores` settings the top-512 dense selection binaries compiled on this L20A were byte-identical between A and B. Before specialization they differed. A separate trace of FP8 1M × 256 showed 17 launches per implementation with identical grid dimensions, block sizes, register counts and shared memory.

[Paired measurements](l20a_selector.csv) alternate AB/BA after warmup and flush 256 MiB before each call. Each pass covers 92 FP8/BF16 cases with seed 731, peaked inputs, pruning off and 65,536-row selector chunks. Each of the 12 full-prefill cases at 128K through 1M uses eight timed pairs per mode. Other cases use 32. The second pass reverses case and implementation order. For each pass the outputs matched across 6,344,918 rows in eager and graph replay, and 8,384 sampled rows passed the benchmark's FP32 check at 1e-5.

The table gives the geometric mean of the per-case candidate/baseline median latency ratios, expressed as percentage changes. Positive means slower.

| Cases | Eager forward | Eager reverse | Graph forward | Graph reverse |
|---|---:|---:|---:|---:|
| All 92 | −0.050% | +0.080% | −0.083% | +0.210% |
| 12 full prefills | +0.012% | −0.005% | +0.017% | +0.017% |

Four case/mode pairs were over 1% slower in both passes. They were FP8 8K × 8192, FP8 56K × 8192 and BF16 1M × 16 in eager mode, plus BF16 256K × 256 in graph mode.

The [additional controls](l20a_recheck.csv) cover all eight shapes that crossed 1% twice in either the initial or the specialized build. Each implementation had two independent instances. Allocate them in ABBA then BAAB order, reverse the shape order, and rotate execution over four balanced orders for 128 measurements per instance and mode. Compare the means of the two instance medians. No case/mode stayed over 1% slower in both allocation orders. FP8 1M × 256 graph replay varied by −3.83% and +3.29% between implementations, with a 9.65% spread between two baseline instances in the second pass. Small-shape timing remains sensitive to the run.

### Reproduce the SM100 sweep

From a checkout containing the tested commits, create two worktrees. Keep the same device and environment for both invocations. The baseline needs the dense fixes to run the full matrix safely.

```sh
git worktree add --detach ../qsa-base cdb6cc07c5cbd59d9193e7850f39f0740d1b8feb
git -C ../qsa-base cherry-pick ff8686b 51a96f7
git worktree add --detach ../qsa-candidate a210b64f3e67a9e5ff2fcba9bcc5dcd0b43273fa
python reproduce/qsa_pr16/compare_sm100.py --base ../qsa-base --new ../qsa-candidate --output forward.jsonl
python reproduce/qsa_pr16/compare_sm100.py --base ../qsa-base --new ../qsa-candidate --reverse --output reverse.jsonl
```

The runner stores all CUDA-event samples in milliseconds. The CSV's `before_isolation_*` columns refer to the earlier `be7b0a8` candidate tested with the same fixed baseline in separate full and non-full sweeps. The software stack was PyTorch 2.14.1+cu130, CUTLASS DSL 4.8.0 and driver 580.196.07.
