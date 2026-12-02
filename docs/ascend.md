# Experimental Ascend backend

This is an initial BF16/FP8 correctness-first backend, not a claim of performance
parity with the NVIDIA implementation. The original performance report covers
CUDA only.

## Environment and installation

Developed against Ascend950DT, CANN compiler 9.2.1, Python 3.12, PyTorch 2.10.0,
torch_npu 2.10.0.post7 and Triton Ascend 3.6.0. Other devices and toolchains need
their own validation. Install the matching vendor stack first; do not install
upstream CUDA Triton over Triton Ascend.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Activate your existing compatible PyTorch/torch_npu/Triton Ascend environment.
export TRITON_CACHE_DIR=/tmp/flashtopk-triton-cache
python -m pip install -e . --no-deps
# pytest is required for the tests.
python -m pytest tests/test_import.py tests/test_ascend.py -q
```

Package import is independent of CuTe, CUDA Python and TVM FFI. NVIDIA users
install `pip install -e '.[cuda,test]'`. Ascend runtime dependencies are deliberately
not auto-installed, since they must match CANN and each other.

Backend modules and configuration use the Ascend name. PyTorch runtime APIs
remain `torch_npu`, `torch.npu` and the `npu` device type.

## Usage

```python
import torch
import torch_npu
import flashtopk

device = torch.device("npu", torch.npu.current_device())
rows, keys, topk = 16, 8192, 2048
q = torch.randn(rows, 32, 128, device=device, dtype=torch.bfloat16)
kv = torch.randn(keys, 128, device=device, dtype=torch.bfloat16)
weights = torch.randn(rows, 32, device=device, dtype=torch.float32) * 0.1
ks = torch.zeros(rows, device=device, dtype=torch.int32)
ke = torch.arange(keys - rows + 1, keys + 1, device=device, dtype=torch.int32)

selector = flashtopk.Selector(topk=topk, dtype=torch.bfloat16, device=device,
                             pruning="off", chunk_size=16, return_scores=True)
selector.plan(rows, keys)
scores, indices = selector.run(q, kv, weights, ks, ke)
# Alternatively: flashtopk.select(q, kv, weights, ks, ke, topk=topk)
```

The example uses the current NPU. To choose another device, call
`torch.npu.set_device(logical_index)` before resolving `device` and constructing
inputs and the selector. Indices are logical indices within any caller-configured
`ASCEND_RT_VISIBLE_DEVICES`; FlashTopK does not change device visibility.
Keep direct kernel launches and graph capture in the selected NPU's current-device
context, for example with `torch.npu.device(device)`.

`select()` dispatches from the input device. Explicit `Selector` construction
requires `device="npu:..."` and matching `dtype=torch.bfloat16` or
`dtype=torch.float8_e4m3fn`; its legacy defaults remain
CUDA/FP8. `torch.ops.flashtopk.select` uses the same device dispatch and preserves
its two-output schema. The planned execution path keeps window checks, adaptive
decisions and recovery on device, without data-dependent host reads in `run()`.
NPUGraph replay is validated in both `GLOBAL` and `RELAXED` modes on 950DT.
`torch.compile(fullgraph=True, backend="npugraph_ex")` is also validated with
strict `GLOBAL` capture. Other compiler backends have separate support limits
described below.

For FP8, convert both operands on the NPU and supply per-key FP32 scales:

```python
q_fp8 = q.to(torch.float8_e4m3fn)
kv_fp8 = kv.to(torch.float8_e4m3fn)
kv_scales = torch.ones(keys, device=device, dtype=torch.float32)
scores, indices = flashtopk.select(q_fp8, kv_fp8, weights, ks, ke, kv_scales,
                                  topk=topk, return_scores=True)
```

`FLASHTOPK_ASCEND_FP8_MODE=native` is the default on the targeted 950DT stack.
The capability probe confirms `MMAD.e4m3e4m3` in machine code, with E4M3FN
operands preserved through matrix multiplication. No full BF16 input buffers
are allocated in this mode. Native FP8 accumulation can differ from BF16
decoding: the dot probe measured errors against decoded BF16 of up to
`1.52587890625e-05` for random inputs and `0.0703125` for wider finite inputs.
These are observed differences for the probe inputs, not universal bounds.

`FLASHTOPK_ASCEND_FP8_MODE=decode` retains compatibility arithmetic: decode the
full KV once per run and query rows one chunk at a time into preallocated BF16
buffers, using device copy/cast kernels. Every finite E4M3FN value is exactly
representable in BF16. Exact selection is relative to the chosen scorer;
native and decoded modes do not promise bit-identical scores or boundary ties.

## Algorithms and configuration

- `FLASHTOPK_ASCEND_MODE=auto` (default): use a short dense score/select path when
  pruning is effectively off and `L <= min(8192, 16 * topk, key_block, 2 * candidate_cap)`;
  otherwise use candidate selection. Effectively off includes `pruning="off"`
  and adaptive pruning rejected by its minimum-length or cost guard.
- `FLASHTOPK_ASCEND_MODE=exact`: score a bounded key segment, select its
  canonical top-k and merge with the running top-k. No whole-sequence score
  matrix or head-score matrix is materialized.
- `FLASHTOPK_ASCEND_MODE=candidate`: score strided samples, choose a per-row gate,
  score surviving key segments and compact passing finite scores into a bounded
  candidate buffer. Select the candidates and exactly rescore bad rows using
  the unpruned streaming path, with device-side triage and recovery masks.
- `FLASHTOPK_ASCEND_KEY_BLOCK=8192`: maximum scores per row in a segment.
- `FLASHTOPK_ASCEND_SAMPLES=2048`: maximum sample keys in candidate mode.
- `FLASHTOPK_ASCEND_CANDIDATE_CAP`: defaults to `max(4 * topk, 16384)`.
- `chunk_size`: query rows per slice, default 32 on Ascend (not CUDA's 65536).

Configuration is captured when creating a selector. The convenience `select`
cache does not track Ascend-specific environment variables; create a new explicit
`Selector` when comparing configurations in one process.

`pruning="off"` scores all blocks. `"always"` enables a score upper bound of
width `FLASHTOPK_ASCEND_PRUNE_COLS=16` (default) or `24`. The allocation-free
production planner retains the first 14 or 22 heads, adds a conservative
Cauchy-Schwarz allowance for omitted positive contributions, and represents
omitted negative heads in two BF16 high/low aggregate rows. ReLU subadditivity
makes the aggregate a safe upper bound, with explicit rounding guards.
Negative weights are supported.
The existing projected planner remains a reference/diagnostic implementation.
Only bounds strictly
below the gate can reject keys. Uncertain/nonfinite arithmetic retains keys.
The 32-head Cube dot is skipped only when every valid key of a 32-key tile is
rejected. Key norms are computed once per call and shared across query slices;
screening emits tile masks for a separate conditional full-score kernel. Surviving
tiles use the original scoring arithmetic, not the bound as their returned
score. Exact mode gates subsequent blocks with the running K-th
score; candidate mode uses its sampled gate and unpruned recovery.

FP8 scales are carried through exact scoring, candidate sampling/compaction,
pruning and recovery. Positive finite scales multiply the upper bound with an
FP32 rounding guard. Zero, negative or nonfinite scales, and unsafe scaled-bound
arithmetic, conservatively retain the key rather than using it to prune.

The conservative allowance includes FP32 arithmetic guards. It assumes FP32 Cube
accumulation and round-to-nearest scalar arithmetic. Nonzero query/weight
elements outside `[2**-30, 2**30]`, or keys whose maximum magnitude is outside
`[1e-15, 1e15]`, conservatively retain keys. This restricts useful pruning, not
the existing full-score input contract. Other compiler/device stacks still
require validation of both the bound and same-scorer bit equality.

`"adaptive"` first rejects unprofitable work with an Ascend-specific cost model.
The current default **chooses full scoring before planning**: separate screening
and refinement were slower even on strongly prunable 950DT inputs. `"always"`
remains available for correctness experiments and performance development.

`FLASHTOPK_ASCEND_PRUNE_COSTS="p,c,b"` and
`FLASHTOPK_ASCEND_PRUNE_COSTS_24="p,c,b"` override the 16- and 24-column costs;
both default to `2,3,1`.
Predicted cost relative to full scoring is
`p * (16 * 131072) / sum(window_lengths) + c + b * tile_survival`.
If both widths have `c >= 1`, adaptive skips planning and probing. Otherwise it estimates the
share of physical 32-key tiles that survive a contiguous probe, and enables
pruning only when predicted cost is at most 1 and the surviving share is below
the threshold. `FLASHTOPK_ASCEND_PRUNE_MIN_KEYS` (default 131072) sets the minimum
KV length; `FLASHTOPK_ASCEND_PRUNE_THRESHOLD` (default 0.25) sets the maximum
estimated surviving share. The coefficients are conservative experimental
settings informed by local measurements, not a portable fitted cost model.
For exercising the estimator, `FLASHTOPK_ASCEND_PRUNE_COSTS=0,0,1` removes the
preparation/screening penalty; this is a test override, not a speedup claim.
With such overrides, planning/probing adds overhead even if adaptive ultimately
chooses full scoring. Adaptive chooses among full scan, 16 and 24 columns on
device; `PRUNE_COLS` selects the width only for `"always"`.

BF16 and decoded FP8 use BF16 matrix products; native FP8 uses E4M3FN matrix
products. Both use FP32 accumulation, per-head ReLU, FP32 weighting and a fixed
head-sum tree. For FP8, the per-key scale is
multiplied **after** the weighted head sum:
`score[r,t] = kv_scales[t] * sum_h(weights[r,h] * relu(dot(q[r,h], kv[t])))`.
Scaling the keys before the dot or scaling individual heads changes this
arithmetic. BF16 uses no scales. Selection is exact relative to these Ascend
scores, not bit-identical to CUDA or an arbitrary GEMM implementation.
Weights can be negative. No gradient is registered for selection.

The internal scorer appends the optional scale argument without changing its
existing positional arguments:
`score_block(q, kv, weights, ks, ke, start=0, end=None, key_indices=None, tile_mask=None, kv_scales=None)`.
It accepts FP8 operands with `native_fp8=True`, FP8 operands decoded on the
diagnostic call by default, or already decoded BF16 operands with scales.
The production caller supplies its configured arithmetic mode explicitly.
Its scales must be contiguous FP32 `[L]`; the public
selector performs flattening and layout normalization before calling it.

## Semantics and limits

- Queries `[rows, 32, 128]` and keys `[keys, 128]` must have the same dtype,
  BF16 or `torch.float8_e4m3fn`, on the same Ascend device. Weights are same-device
  FP32 `[rows, 32]`. FP8 requires same-device FP32 `kv_scales` with exactly
  `keys` elements; any shape with that element count is accepted and flattened.
  BF16 keys take no `kv_scales`.
- `1 <= topk <= 4096`; `keys <= 2**31 - 1`. Recovery row IDs also require each
  query chunk to fit INT32. Pointer offsets use 64-bit arithmetic. The native device pair selector
  compares integer indices directly, removing the old `2**24` float-index
  restriction. No CPU selection fallback is used.
- Windows satisfy `0 <= ks <= ke <= keys`. Window tensors are same-device int32
  or int64. Noncontiguous inputs are copied. Output buffers must be contiguous,
  same-device and have the documented shape/dtype. Default `run()` validates
  windows on device, sanitizes invalid rows to empty windows and fills their
  outputs with `(-inf, -1)`. `last_info.window_errors` is device int64 `[1]`
  containing the invalid-row count. `Selector.run_checked(...)` runs and
  synchronizes to raise for invalid windows; `Selector.check_status()` explicitly
  checks the most recent call. Shape/dtype/device errors still raise eagerly.
- Scores descend; ties (including signed zero) use ascending key index.
  Nonfinite final scores, including those produced by scaling, are excluded.
  Missing finite entries are `(-inf, -1)`.
  Use finite operands for meaningful numerical results: hardware dot products
  and ReLU do not necessarily propagate every NaN/inf operand to the final score.
- Candidate counts include entries beyond capacity. Overflow or too few valid
  selections trigger full-window recovery for those rows. Recovery does not
  repair nonfinite arithmetic or certify arbitrary upstream score errors.
- `last_info.health[0/1/3/7]` records overflow rows, underfilled rows, maximum
  candidate count, and recovered rows. These describe the initial candidate
  pass. The exact path has zero recovery counters.
- `last_info.pruned` means at least one slice selected the bound path, not that
  it necessarily rejected a key; `prune_cols` reports 0, 16 or 24.
  `estimate` is the most recent adaptive tile-survival probe, or `None` without
  a probe. `pruning_stats` is device int64 `[screened_tiles, live_tiles]`, summed
  across slices and blocks, excluding probes, unpruned blocks and recovery.
  Screened tiles include out-of-window tiles. Reading these tensors synchronizes;
  the next call overwrites them, like `health`.
- Plan reserves persistent scoring, candidate, integer pair selection, planner,
  control/status and decode buffers. With contiguous inputs, a sufficient plan
  and caller-provided `out`, execution reuses these buffers and writes directly
  to outputs. Layout normalization, output allocation when `out` is absent and
  workspace growth can still allocate. Plan/warm up before attempting capture.
  Failed workspace allocations leave the existing plan usable.
  The validated 950 path has neither device-dependent Python reads nor
  synchronous launcher lock initialization.
- A selector owns mutable scratch buffers: do not run the same instance
  concurrently across streams. Paged KV and other head dimensions are not
  implemented.

`workspace_bytes(..., device=device)` (using the resolved NPU device above) estimates **planned persistent tensor
storage**, including pair-selector scratch, both planner widths, control/status,
score scratch and conservative decode storage. Native FP8 and BF16 plans omit
the decode buffers; the benchmark reports actual planned bytes separately from
this conservative estimate. The estimate excludes caller inputs,
returned/caller-provided outputs, allocator overhead and compiler storage.
It is not a peak-memory bound. Measure
`torch.npu.max_memory_allocated()` for an actual call. Reducing query
`chunk_size`, key block or candidate capacity changes the memory/work tradeoff.
In compatibility mode, decode buffers reserve
`2 * (min(R, chunk_size) * 32 * 128 + L * 128)` bytes
of persistent BF16 storage. Reducing `chunk_size` reduces query decode storage;
KV decode storage covers all keys. In indices-only mode, output score scratch
is chunk-sized rather than `R * topk`; caller-visible indices still span all rows.
The launcher can use a small transient runtime workspace outside these tensors;
the R=3 steady-state test permits a 512-byte allocator block on this stack.
Runtime workspace requirements can depend on launch geometry.

## NPUGraph replay

The tested profile uses fixed shapes, contiguous input buffers, a sufficient
plan, warmup outside capture and preallocated outputs. Keep the selector and
its input/output buffers alive while replaying:

```python
out = (torch.empty((rows, topk), device=device, dtype=torch.float32),
       torch.empty((rows, topk), device=device, dtype=torch.int32))
selector.plan(rows, keys, warmup=True)
for _ in range(3):
    selector.run(q, kv, weights, ks, ke, out=out)
torch.npu.synchronize()
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph, capture_error_mode="global"):
    selector.run(q, kv, weights, ks, ke, out=out)
# Update the existing input/window buffers without changing their shapes.
graph.replay()
```

Twelve pipeline graph tests cover BF16/native FP8, both capture modes, query
chunks of 2 and 32, changed inputs/windows, invalid-window status reset and
scan/16/24 decisions. A 67-row graph switches among 0/1/64/65 bad rows, including
the transition from packed-row to whole-chunk recovery. Twenty additional
selector graph cases cover both modes, large K, high integer indices and
strided/unaligned output views. FP8 callers must supply scales in both warmup
and capture calls.

On 950, window-validation and statistics atomics use the native SIMT lowering.
The SIMD lowering inserts locks initialized by synchronous host copies, which
prevents strict capture. The planned path's launcher metadata is checked for
such copies. Mixed Cube/vector kernels retain their required synchronization;
disabling it corrupts the score stream even with private output buffers.

## torch.compile

The validated compiler backend is `npugraph_ex`:

```python
def select_op(q, kv, weights, ks, ke, kv_scales):
    return torch.ops.flashtopk.select.default(
        q, kv, weights, ks, ke, kv_scales, topk, "adaptive", 16, True,
    )

compiled_select = torch.compile(
    select_op, backend="npugraph_ex", fullgraph=True,
    options={"capture_error_mode": "global"},
)
```

All six BF16, decoded-FP8 and native-FP8 combinations with/without returned
scores passed changed-input checks under each of `GLOBAL` and `RELAXED`.
Replay invokes the Python custom-op body zero times; this is device graph
execution rather than an eager fallback. The isolated compiler/capture probe
suite reports five passed tests and one explicitly unsupported TorchAir case.

TorchAir's separate `backend="npu"` is not supported by this release. The base
environment lacks protobuf metadata; supplying protobuf 7.36.2 in an isolated
validation directory exposes the remaining converter issue: TorchAir maps the
name `select` to its three-input AscendIR `Select`, which does not match this
operator's six tensor inputs. A dedicated converter is required. The probe
reports this backend as unsupported, not as a successful compile.

## Tests and performance

The Ascend tests separate exact canonical selection against the same scorer from
numerical comparison with independent CPU FP32 (BF16) and FP64 (FP8) references.
They cover tails, windows, ties, empty inputs, output reuse, chunk consistency,
scaled bounds, extreme/nonfinite scales and forced overflow/underfill recovery.
Extended large-k checks are opt-in.

The final device-driven implementation passed 451 hardware/core tests on the
950DT stack above, including extended K=777/2048/4096, both graph modes,
device recovery, score bounds, output reuse, immediate selector workspace
release and recovery after a failed workspace-growth allocation. The earlier
221-test host-driven result is historical.

```bash
python benchmarks/bench_ascend.py --rows 16 --keys 8192 --topk 2048 --mode both
python benchmarks/bench_ascend.py --mode auto --pruning always --prune-cols 24 --reuse-out
python benchmarks/bench_ascend.py --dtype fp8 --rows 16 --keys 8192 --topk 2048 --mode both
python benchmarks/bench_ascend.py --rows 16 --keys 131072 --topk 64 --mode both --pruning all --workload prunable
FLASHTOPK_ASCEND_EXTENDED=1 python -m pytest tests/test_ascend.py tests/test_ascend_execution.py tests/test_ascend_control.py tests/test_ascend_selection.py tests/test_ascend_pruning_widths.py tests/test_import.py -q
python -m pytest tests/test_ascend_compile.py -q
```

The benchmark defaults to `torch.npu.current_device()`. Use `--device npu:INDEX`
or `--device INDEX` to select a logical NPU explicitly; `--device npu` also uses
the current NPU. It keeps all allocations, kernel launches, timing events and
memory measurements in that device's context and records its resolved index and
name in JSON. It does not set or override visible-device environment variables.

The benchmark verifies results before timing and uses explicit Ascend
synchronization. Its dense baseline uses the same scorer and canonical
selection to isolate streaming/candidate effects; it is not cuDNN/DeepGEMM,
an optimized vendor Top-K baseline, or a model end-to-end benchmark. Report
latency together with peak memory and recovery frequency; no speedup is guaranteed.
`--dtype bf16` is the default; `--dtype fp8` converts both operands on the NPU
and constructs positive FP32 per-key scales in `[0.5, 1.5)`. Input construction
is outside timing. `--fp8-mode native` is the default;
`--fp8-mode decode` includes compatibility decoding in each timed call. Calls include
post-reduction scaling, scoring and selection, including the dense same-scorer baseline and optional
`--bf16-matmul` comparison. JSON records identify the dtype, scale construction
and decode storage. `--mode auto` is the default; `--mode both` compares explicit
exact/candidate. `--reuse-out` allocates reusable outputs before timing.
JSON records include requested mode, planned persistent workspace bytes, output
buffer bytes, window errors, health and pruning statistics. Status reads and
bitwise verification occur outside timing. The dense diagnostic baseline
allocates full scores and pair-selector scratch; it does not share the planned
selector's allocation contract. The measurements below are historical BF16 results;
they do not establish FP8 correctness-test passes or FP8 performance.

### Current execution smoke records

[ascend_execution_alignment_results.jsonl](../benchmarks/ascend_execution_alignment_results.jsonl)
contains the final smoke records. Native FP8 with R=4, L=257, K=7, query chunk=2,
key block=128 and reusable outputs passed bitwise verification for all six
exact/candidate and off/always/adaptive combinations, including 24-column
`always`. Planned storage was 818040 bytes; each measured call's peak increment
was 512 bytes. Starting allocation remained stable between configurations after
fixing selector/executor ownership. A BF16 R=4, L=65, K=7 `auto` case selected
the direct dense path and also passed verification.

Records include synchronized latency and memory after two warmups and five
timed calls. These short random-input runs validate execution and buffer reuse;
they are not model speedups or CUDA performance-parity measurements.

### Historical initial local measurements

On Ascend950DT with the environment above, random BF16 inputs, 16 query rows,
full windows, K=2048, chunk_size=16, key_block=8192, return_scores=True:

- 8K keys: dense same-scorer 0.243 ms, exact 0.528 ms, candidate 1.169 ms.
- 128K keys: dense same-scorer 2.320 ms, exact 6.618 ms, candidate 2.994 ms.
- 256K keys: dense same-scorer 4.552 ms, exact 12.267 ms, candidate 4.940 ms.
- At 256K, total peak PyTorch-allocated Ascend memory was about 201.9 MiB for
  dense, 90.5 MiB for exact and 97.4 MiB for candidate. The candidate path
  recovered no rows in these random-input measurements.

Times are synchronized wall-clock averages of 5 calls after 2 warmups, not
medians, full-prefill measurements or model speedups. These prototypes reduce
long-KV memory usage but did **not** beat the same-scorer dense baseline in
these measurements. Native BF16 matmul plus selection at 256K took 2.790 ms
with about 1.58 GiB total peak allocation, but has different dot-product
rounding and is not the bitwise reference. Raw records were saved locally as
`benchmarks/ascend_smoke_results.jsonl` (not included in this checkout).

These measurements predate the device-side pair selector and device-driven
execution and must be rerun before evaluating the new path.
Recalibrate with real trained indexer inputs before tuning adaptive
pruning. CUDA numerical/performance regressions still require an SM90/SM100
machine; collecting and skipping those tests on Ascend is not CUDA validation.

### Historical score-bound validation and measurements

The earlier projected score-bound implementation was validated on the same 950DT stack with
same-scorer bit comparisons, direct bound-dominance checks, signed weights,
nonfinite/range fallbacks, equality at the gate, tails, output reuse, recovery,
and extended K=777/2048/4096 cases. A fused bound/conditional-Cube experiment
hung locally, including with an explicit barrier; that path is not enabled.
That implementation used separate screening and refinement launches. These
results do not validate the new fixed-head production planner or 24-column path.

The historical raw records were saved locally as
`benchmarks/ascend_pruning_results.jsonl` (not included in this checkout).
They used 16 rows, K=64, full windows, chunk_size=16, key_block=8192,
return_scores=True, two warmups and five timed calls per configuration.
The `prunable` workload has collinear positive heads, strong keys at the start
and small keys elsewhere; it is a synthetic pruning test, not trained input.

- At 128K keys, candidate `off/always/adaptive` took 2.963/9.517/2.991 ms.
  `always` kept 1024 of 65536 screened tiles (1.5625%) and recovered no rows.
  Total peak allocation was about 64.7/65.2/64.7 MiB, respectively; the dense
  same-scorer baseline took 2.250 ms and peaked at about 112.6 MiB.
- At 1M keys, candidate `off/always/adaptive` took 16.745/55.155/16.715 ms.
  `always` kept 8192 of 524288 screened tiles (1.5625%) without recovery.
  Total peak allocation was about 291.2/295.2/291.2 MiB; the dense baseline
  took 16.865 ms and peaked at about 749.8 MiB.
- With test-only costs `0,0,1`, adaptive selected pruning for the synthetic
  workload (estimated survival 0). It rejected the random workload at estimated
  tile survival 0.9961 for exact and 0.8223 for candidate. These probes add overhead.

All benchmark configurations passed bitwise verification before timing. The
default cost guard selected full scoring without a probe, avoiding the measured
pruning overhead. These short wall-time averages demonstrate correct skipping
but **no end-to-end pruning speedup**; run-to-run variation, especially in the
host-driven exact path, is not evidence that identical full-scan policies have
different algorithmic performance. The default coefficients deliberately reject
the current path rather than fitting a speedup that the measurements do not show.
