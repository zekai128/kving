# Blog notes

Running log of each step: what changed, which bottleneck it removed, what we predicted, what
we measured, and the takeaway. Raw results live in `results/`; regenerate any table with
`analyze.py` (commands at the end of this file). Code for each step: one git commit per step
(see "Commits").

## The project in one paragraph

A "mini-vLLM" on pretrained GPT-2 small (124M params, 12 layers, 12 heads × 64 dims, fp32,
max context 1024) in PyTorch, on an RTX 4070 Super (12 GB, 504 GB/s). Each step replaces
GPT-2's attention module with our own (monkeypatched into every `GPT2Block`), and adds an
engine that schedules requests. Every engine runs the same traces through the same harness and
must reproduce the step 0 outputs token for token, so each step's gain is measured, not
claimed. Style model: Simon Boehm's matmul post (a ladder of measured steps).

## Methodology (built before any engine, 2026-10-28 → 11-07)

Decision (2026-10-27): build the evaluation framework first and run every engine, including
the slow serial ones, through it.

- **Engine interface** (`engines.py`): `add_request(req)`, `step() -> StepResult` (one
  iteration of the engine, not a whole request), `has_work()`. The harness owns the clock.
- **Traces** (`gen_trace.py`): seeded; prompts are real text cut from tinyShakespeare.
  `mixed` workload: prompt and output lengths lognormal (median 128, σ 0.8), clipped to
  16..512, prompt + output ≤ 1024. Request contents depend only on the seed, so traces at
  different rates contain the same requests (same ids, prompts, lengths) with different
  Poisson arrival times. `rate inf` = everything arrives at t=0 (saturation run).
  `shared_prefix` workload (400-token shared prompt + 16–64 token suffix) is ready for step 6.
- **Load generator** (`bench.py`): a separate client process sends requests over a
  `multiprocessing.Queue` at their arrival times (open loop, so a slow engine builds a queue
  instead of slowing arrivals). The server drains the queue, steps the engine and records
  per-request times (arrival, admit, first token, finish, preemptions, tokens) and per-step
  records (duration, prefill/decode tokens, running count, queue length, KV used/reserved).
  A warmup runs a few requests first so one-time startup costs aren't timed.
- **Metrics** (`analyze.py`, computed after the run from the raw records):
  - throughput = output tokens / (last finish − first arrival)
  - TTFT = first token − arrival (includes queueing); queue = admit − arrival
  - TPOT = (finish − first token) / (output tokens − 1)
  - mean_batch = mean running requests per step; decode_step_ms = mean duration of steps
    with no prefill
  - kv_util = KV tokens actually cached / KV tokens reserved (averaged over steps)
  - preemptions, peak GPU memory
  - correctness: every request's tokens equal the reference run's tokens
  - **goodput (primary metric)**: the highest tested rate at which p99 TTFT ≤ 2 s and p99
    TPOT ≤ 50 ms, with every request finished
- **Traces used:** n20 (rates 2, 20, inf) for steps 0–4 while developing; n200 (rates 2, 4,
  6, 8, 12, 16, inf) from step 3 on, because n20 is too short to reach steady state (see
  step 4: n20 said continuous and paged both sustain 20 req/s; n200 showed capacity is
  ~8–12).
- **Correctness references:** n20 → the step 0 (`no_cache`) run; n200 → `continuous_b8`
  rate inf (no_cache wasn't run at n200; it would take far too long, and continuous_b8
  matched no_cache at n20).

## Overview: all engines on n20, rate inf (saturation)

| step | engine | throughput tok/s | TTFT p99 s | TPOT p50 ms | TPOT p99 ms | mean batch | kv_util | peak GB |
|---|---|---|---|---|---|---|---|---|
| 0 | no_cache | 161 | 14.65 | 5.1 | 10.8 | 1.0 | – | 0.65 |
| 1 | serial_kv | 262 | 10.30 | 3.8 | 3.8 | 1.0 | 0.24 | 0.66 |
| 2 | static_b8 | 692 | 2.71 | 4.5 | 4.5 | 3.2 | 0.10 | 1.70 |
| 3 | continuous_b8 | 868 | 1.47 | 5.4 | 5.8 | 4.5 | 0.14 | 1.19 |
| 4 | paged | 1339 | 0.116 | 6.7 | 8.3 | 7.2 | 0.23 | 1.19 |
| 5 | paged_kernel (v1) | 1355 | 0.114 | 5.2 | 6.1 | 7.2 | 0.23 | 1.19 |

n20 goodput (tested rates 2 and 20 only): serial_kv none, static_b8 2, continuous_b8 20,
paged 20. Coarse; see the n200 table below for the real ranking.

## Overview: n200 sweep (steps 3–5)

| engine | goodput req/s | saturation tok/s | mean batch | decode step ms | TPOT p99 ms (inf) | kv_util | preemptions | peak GB |
|---|---|---|---|---|---|---|---|---|
| continuous_b8 | 8 | 1378 | 7.1 | 5.11 | 6.1 | 0.26 | 0 | 1.22 |
| paged | 12 (borderline: TTFT p99 1.905 s) | 1582 | 18.7 | 12.67 | 22.0 | 0.75 | 9 | 1.36 |
| paged_kernel (v1) | ≥16 (highest tested; TTFT p99 0.098 s) | 2927 | 18.7 | 6.45 | 10.5 | 0.75 | 9 | 1.22 |

Per-rate detail (TTFT p99 in s / TPOT p99 in ms):

| rate | continuous_b8 | paged | paged_kernel (v1) |
|---|---|---|---|
| 2 | 0.014 / 5.7 | 0.013 / 5.5 | 0.015 / 7.3 |
| 4 | 0.017 / 5.8 | 0.015 / 6.8 | 0.015 / 7.8 |
| 6 | 0.416 / 5.9 | 0.014 / 8.4 | 0.015 / 7.3 |
| 8 | 0.881 / 6.1 | 0.015 / 9.5 | 0.015 / 8.2 |
| 12 | **4.04** / 6.0 | 1.905 / 20.8 | 0.016 / 9.6 |
| 16 | **7.90** / 6.1 | **4.54** / 22.8 | 0.098 / 9.3 |
| inf | 20.26 / 6.1 | 16.59 / 22.0 | 8.14 / 10.5 |

(bold = misses the 2 s TTFT SLO.) TTFT is the binding SLO throughout; TPOT stays far under
50 ms for every engine, so goodput here is a capacity story: once the arrival rate exceeds what
the engine can process, the queue grows and TTFT explodes.

## Setup: our own attention module (2026-10-07 → 10-24)

- Load GPT-2 small from Hugging Face (`inference_no_cache.py`), then replace each block's
  attention with `MyAttention` (`attention.py`), which reuses the pretrained fused `c_attn`
  (768 → 2304, Q/K/V) and `c_proj` weights and reimplements the math: split heads,
  q·kᵀ/√64, causal mask, softmax, ·V, merge heads, projection.
- Verified against HF's attention by `check_attention.py` (max diff 4.6e-5).
- Why: every later step changes exactly this module (where K/V live, how they're read),
  so we must own it.

## Step 0: no cache, serial (baseline, `no_cache`, 2026-11-07)

- One request at a time. Every decode step reruns the model on prompt + all generated
  tokens and keeps the last position's logits. Greedy decoding.
- Its outputs are the correctness reference (matches HF `generate()` greedy).
- n20 rate inf: 161 tok/s; TPOT p50 5.1 ms but p99 10.8 ms, because the work per token grows
  with sequence length (each step recomputes K/V for the whole sequence: O(n²) total work
  per request); TTFT p99 14.7 s because requests wait for everyone ahead of them.
- Bottleneck: recomputing K and V for every past token on every step.

## Step 1: preallocated KV cache, serial (`serial_kv`, 2026-11-18)

- `SerialPreallocKVAttention`: per layer, a K and a V buffer of `[1, 12, 1024, 64]`,
  allocated once. Prefill writes the prompt's K/V to columns 0..T−1; each decode step
  computes K/V for the one new token only, writes it at column `cache_pos`, and attends over
  columns 0..cache_pos (no mask needed: the new token may see everything cached).
- Engine passes `prefill`, `cache_pos`, `position_ids` through the model's kwargs.
- n20 rate inf: 262 tok/s (+63% over no_cache); TPOT 3.8 ms flat at p50 and p99 (no_cache
  5.1 / 10.8): decode cost no longer grows with length. kv_util 0.24: three quarters of the
  1024-token buffer is never used by a typical request.
- Finding: a bare T=1 forward of GPT-2 small takes ~3.2 ms regardless of the work in it, so
  decode is **overhead-bound** (kernel launches + Python), not compute- or memory-bound.
  That means one sequence uses a tiny fraction of the GPU, and batching should be almost
  free.
- Decided (2026-10-27) to skip a separate "growing `torch.cat` cache" step: at batch 1 it
  would measure about the same as preallocation and leads nowhere. Mention HF's
  `DynamicCache` in the text instead.
- Bottleneck now: one request at a time; TTFT is all queueing (p99 10.3 s).

## Step 2: static batching (`static_b8`, 2026-11-21)

- `StaticBatchPreallocKVAttention`: cache `[8, 12, 1024, 64]` per layer. The engine takes up
  to 8 waiting requests, **left-pads** their prompts to the longest (so every row's newest
  token sits in the same column), prefills them together, and decodes the whole batch until
  every request in it finishes; only then does it admit the next batch.
- Masks: causal + padding in prefill, padding only in decode. Kwarg `pad_len [B]` instead of
  a full `[B, T]` mask. Masked scores are filled with `finfo.min`, not −inf: pad query rows
  are fully masked, and −inf there gives softmax NaN; with `finfo.min` they come out uniform
  (and ignored), while in real rows masked weights still underflow to exactly 0. Position
  ids are shifted by `pad_len` so each request sees positions 0, 1, 2, … as when run alone.
- n20 rate inf: 692 tok/s (2.6× serial_kv); TTFT p99 2.7 s (serial_kv 10.3); goodput 2
  req/s (serial_kv: none of the tested rates).
- TPOT went up slightly, 3.8 → 4.5 ms: the extra mask kernels. The decode step is ~4.5 ms
  flat from B=1 to B=16 (overhead-bound, confirming step 1's finding): 8 rows cost the same
  as 1, which is where the throughput comes from.
- Waste this exposes:
  - finished rows keep running (and occupying their slot) until the longest request in the
    batch is done: mean batch 3.2 of 8, kv_util 0.10
  - a newly arrived request waits for the whole batch to finish (head-of-line blocking)
  - padding: short prompts pay for the longest prompt's columns
  - peak memory 1.70 GB: batched prefill materializes `[B, 12, T, T]` scores at the padded T

## Step 3: continuous batching with fixed slots (`continuous_b8`, 2026-11-22)

- Orca-style iteration-level scheduling. `ContinuousBatchKVAttention`: the cache has 8 rows
  ("slots"); each request owns one slot for its whole life, starting at column 0 (no
  padding). A finished request frees its slot immediately; a waiting request takes a free
  slot on the next step.
- Each step is either a prefill of one newcomer into a free slot (prefill first, one per
  step) or one decode token for every running request.
- Decode: scatter each row's new K/V to `[slot_ids[b], :, cache_pos[b]]`; gather the batch's
  slots up to the longest row (`max_len`); per-row causal cutoff mask (columns past a row's
  newest token may hold stale K/V from the slot's previous request).
- Engine state: `slots: list[Running | None]`, `Running(req, generated)`; length, position
  and "finished?" are derived, not stored.
- n20 rate inf: 868 tok/s (static 692); TTFT p99 1.47 s (2.71); at rate 2, TTFT p99 13 ms
  (static 0.80 s): no more waiting for a batch to drain. mean batch 4.5. n20 goodput 20
  req/s, but n200 shows the real capacity: goodput 8 req/s, saturation 1378 tok/s.
- Decode step 5.1 ms (static 4.5): suspect the per-layer `cache_pos.max().item()` (a GPU →
  CPU sync per layer) plus scatter/gather kernels.
- Bottleneck now: **memory, not compute.** Every slot reserves 1024 tokens of K/V
  (12 layers × 2 × 768 × 4 B = 73.7 KB per token → 75 MB per slot, 604 MB for 8), but n200
  kv_util is 0.26: three quarters of the reserved memory is empty. The batch can't grow past
  8 because the slots are sized for the worst case.

## Step 4: paged KV cache, gathered in PyTorch (`paged`, 2026-11-27)

- `PagedKVAttention`: per layer, one shared pool of 512 blocks × 16 tokens,
  `[512, 16, 12, 64]` (token-major inside a block) = 8192 tokens, **the same memory as step
  3's 8 × 1024**. A request's K/V lives in whatever blocks it was given, listed in order in
  its block table; blocks need not be contiguous.
- Writes: `slot_mapping` gives each new token's flat slot (`block * 16 + offset`); written
  through a flat view of the pool. Decode read: `pool[block_tables]` gathers each row's
  blocks into a padded rectangle → reshape → transpose → the same masked attention as step 3.
- `PagedEngine`:
  - `Seq(req, generated, blocks)` wraps the harness's request and lives in exactly one of
    `waiting` / `running`; the free list is a Python list.
  - Admission: up to `MAX_RUNNING = 32` running, and only if after the prefill every running
    seq (incl. the newcomer) could still start a new block on the next decode:
    `free − needed ≥ len(running) + 1`.
  - Decode growth walks running seqs oldest first; a seq whose newest token starts a new
    block gets one; if the pool is empty, the **newest** running seq is preempted.
  - Recompute-style preemption: free its blocks, keep its generated tokens, put it at the
    front of `waiting`; re-admission prefills prompt + generated and continues.
- Correctness: all runs match. Tiny-pool stress test (47 / 90 / 180 blocks): 11 / 7 / 4
  preemptions, all outputs still match no_cache.
- n200 results: mean batch 18.7 (continuous 7.1), kv_util 0.75 (0.26), goodput 12 req/s
  (8), 5–9 preemptions, no thrashing.
- **But saturation throughput only +15% (1582 vs 1378 tok/s):** 2.6× the batch, yet the
  decode step went from 5.1 to 12.7 ms. Above batch ~8 we left the overhead-bound regime,
  and decode attention became the cost. TPOT p50 rose from 5 to 15 ms at rate ≥ 12 (still
  under the 50 ms SLO).
- Diagnosis (measured in step 5's microbenchmark): the PyTorch reference path takes
  0.92 ms per layer at B=19, lens 100–800, i.e. ~11 ms of the 12.7 ms step. It copies every
  row's blocks into a rectangle padded to the batch's longest row, then runs masked matmuls
  over the padding. Paging fixed memory capacity but made each step read and copy far more
  than the KV that's actually needed.
- n20 artifact worth mentioning: on n20, continuous and paged both "sustain 20 req/s"; the
  trace is too short to build a steady-state queue. n200 shows real capacity is ~8–12 req/s.

## Step 5: paged attention CUDA kernel

Goal: replace step 4's gather + padded masked matmuls with one kernel that reads each row's K/V
straight from the pool through its block table: no copy, no padding, no mask.

Why it's a bandwidth problem: decode attention does ~0.5 FLOP per byte of KV read (each fp32
K/V element is read once and used in one multiply-add), far below the GPU's ridge point
(~70 FLOP/byte fp32 on the 4070 Super), so it's a memory-bound algorithm: the goal is to
approach peak DRAM bandwidth (504 GB/s = 192-bit bus × 21 Gb/s; ~85–90% is practically
reachable). Contrast for the post: decode GEMMs have intensity ≈ B/2 FLOP/byte in fp32, so
batching raises their intensity, but attention's intensity stays constant with batch, because
each request reads its own KV.

### Setup (2026-11-27)

- Toolchain: system nvcc is 12.0 but torch is built for CUDA 13.0, so we pip-installed
  ninja + nvidia-cuda-nvcc/crt/nvvm 13.0.* (`--user`). Builds need
  `CUDA_HOME=~/.local/lib/python3.12/site-packages/nvidia/cu13` and
  `TORCH_CUDA_ARCH_LIST=8.9` (set in `paged_attention_ext.py` before importing
  `torch.utils.cpp_extension`). Inspecting SASS (`cuobjdump`) needs the system nvcc 12.0 build,
  because the system cuobjdump can't read CUDA 13 cubins.
- `paged_attention.cu`: kernel + C++ wrapper. The wrapper validates everything the kernel
  assumes (CUDA, contiguous, fp32 / int64, `q [B, H, D]`, pools `[N, 16, H, D]`, head_dim == 64,
  max_blocks × block_size ≤ 1024) and launches one block per (b, h). The kernel itself only
  sees raw pointers and does its own stride math.
- `paged_attention_ext.py`: builds the extension; `paged_attention_ref` = step 4's PyTorch decode
  math, as the reference.
- `check_paged_attention.py`: correctness cases with shuffled (non-contiguous) blocks: len 1,
  len 15/16/17 (block edges), len 1024 (full context), mixed short + long, B=32 random lengths;
  tolerance 1e-4. Then a timing table: achieved GB/s = K+V bytes / kernel time.
- Engine wiring: `PagedKVAttention(use_kernel=True)` calls the kernel in decode (prefill stays
  in PyTorch); `PagedKernelEngine` ("paged_kernel") is `PagedEngine` with that flag. Scheduling,
  blocks and preemption are unchanged, so any difference is the kernel.

### v1: straightforward kernel (2026-12-02)

- One block per (request, head), 64 threads = one per head dim.
- QKᵀ: serial loop over tokens; per token, each thread multiplies one q·k element, then a
  shared-memory tree reduction (7 `__syncthreads` per token). Scores in shared `attn_scores[1024]`.
- Softmax: numerically stable (subtract the max before `expf`, so exponentials can't
  overflow), with two-stage reductions for the max and the sum: each thread first reduces its
  strided slice of scores in a register, then a shared-memory tree combines the 64 partials, and
  thread 0 broadcasts the result through a `__shared__` variable (+ barrier).
- V: each thread owns one output dim and loops over all tokens, accumulating in shared memory.
- Bugs hit while writing it (good material on how CUDA code fails):
  - max reduction looped to `MAX_LEN` instead of `seq_len` (read stale scores), used `+`
    instead of `fmaxf` in the tree, was missing the barrier after thread 0's broadcast, and
    stepped `i++` instead of `i += HEAD_DIM`
  - exp-sum indexed the 64-entry reduction buffer with the token index → out of bounds →
    `cudaErrorIllegalAddress`; threads with no tokens left stale values in their slots (fix:
    accumulate in a register, write once)
- Registers vs shared vs local memory (came up while writing it): a per-thread variable lives in
  a register unless it's an array indexed at runtime, too large, or the kernel runs out of
  registers (255 per thread max); then it spills to "local memory", which is off-chip DRAM
  (cached), not shared memory.

Microbenchmark (ref = step 4's PyTorch path):

| B | lens | ref ms | v1 ms | v1 GB/s | % peak |
|---|---|---|---|---|---|
| 1 | 1024 | 0.109 | 0.374 | 17 | 3% |
| 4 | 100..400 | 0.118 | 0.116 | 56 | 11% |
| 8 | 100..400 | 0.119 | 0.149 | 93 | 18% |
| 8 | 800..1000 | 0.491 | 0.409 | 112 | 22% |
| 19 | 100..800 | 0.841 | 0.329 | 151 | 30% |
| 32 | 100..800 | 1.688 | 0.428 | 214 | 43% |
| 32 | 800..1000 | 2.334 | 0.607 | 295 | 59% |

v1 loses to PyTorch at small B (0.374 vs 0.109 ms at B=1) and wins at large B, where the
reference pays for padding and copies (2.5–3.9× at B=19–32). The engine runs at mean batch ~19,
which is why v1 already helps end to end.

End to end (n200, `paged_kernel` vs `paged`, the PyTorch paged path):
saturation 2927 vs 1582 tok/s (+85%); decode step 6.45 vs 12.67 ms at mean batch 18.7;
goodput ≥16 vs 12 req/s (16 was the highest rate tested; TTFT p99 0.098 s, so the true value is
higher); peak memory 1.22 vs 1.36 GB. All outputs correct.

Why v1 is slow: each thread has one 4-byte load in flight per token, and the per-token
barriers stop any overlap across tokens. Bandwidth = bytes in flight / latency (Little's law),
so ~600 ns per round trip × 1024 tokens ≈ the whole kernel time at B=1. Latency-bound, not
bandwidth-bound.

### v2 M1: thread groups + warp shuffles in QKᵀ (2026-12-03)

- Groups of 4 threads per token, 16 dims per thread → 16 tokens in flight per block
  (8 per warp). `group = tid / 4`, `lane = tid % 4`.
- q loaded once into 16 registers; K loaded with unrolled loops, so each thread issues 16
  independent loads before the FMAs (global loads are non-blocking: a warp stalls only at
  first use).
- Combine the 4 partials with `__shfl_xor_sync` (xor 1, xor 2): register-to-register,
  every lane ends with the sum (butterfly), no shared memory, no barrier.
- Warp-uniform loop (`i += 16` while `i < seq_len`) + a `valid` flag that guards only the
  loads and the score write, so every lane always reaches the shuffles.
- No barriers inside the loop; one `__syncthreads()` before the softmax. (Per-iteration sync
  costs a sum of maxes over warps; one final sync costs a max of sums.)

Prediction: Amdahl, assuming QKᵀ ≈ half of v1's time → under 2× at B=1.

| B | lens | v1 GB/s | v2 GB/s | v2 % peak | v2/v1 |
|---|---|---|---|---|---|
| 1 | 1024 | 17 | 63 | 13% | 3.76× |
| 4 | 100..400 | 56 | 194 | 38% | 3.44× |
| 8 | 100..400 | 93 | 349 | 69% | 3.75× |
| 8 | 800..1000 | 112 | 343 | 68% | 3.07× |
| 19 | 100..800 | 151 | 440 | 87% | 2.92× |
| 32 | 100..800 | 214 | 398 | 79% | 1.86× |
| 32 | 800..1000 | 295 | 461 | 91% | 1.56× |

v2 now beats the PyTorch reference at every size (B=1: 0.099 vs 0.109 ms).

**Correction (2026-12-05): this table was measured with a warm L2** (see "Benchmark fix" below):
the cases whose KV fits in the 48 MB L2 (B ≤ 19 here) read partly from cache, so their GB/s
overstate DRAM bandwidth (e.g. "87%" at B=19 was really ~70% cold). The B=32 800..1000 row
(176 MB) is unaffected. Cold-L2 M1 numbers are in the M3 table.

Takeaways:
- The prediction was wrong because its assumption was: v1's QKᵀ loop (7 barriers per token)
  dominated; the barrier-free V loop was already cheaper. Measure the split before applying
  Amdahl.
- Large B is now near the practical roof (87–91%). Small B is still parallelism-bound: B=1 has
  only 12 blocks for 56 SMs (motivates split-K).

Concepts the M1 discussion covered (for the post's explanations):
- Global loads are asynchronous: issuing one doesn't stall; the warp stalls at the first
  instruction that uses the loaded register (scoreboard). So independent loads overlap, and
  memory behaves like a pipeline: ~600 ns latency, but many requests in flight.
- Little's law: bandwidth = bytes in flight / latency. Filling 504 GB/s at ~600 ns needs ~300 KB
  in flight across the GPU, so the lever is memory-level parallelism (more independent loads
  per thread, more warps), not fewer FLOPs.
- Roofline vocabulary: arithmetic intensity = FLOPs / bytes (a ratio of counts); FLOP/s is a
  rate; ridge point = peak FLOP/s / peak bytes/s. Below the ridge, an algorithm is
  memory-bound; "bound" only becomes a useful word once an implementation is near one of the
  roofs. v1 was near neither: latency-bound.
- SIMT: a warp (32 threads) issues one instruction at a time for all active lanes. Divergent
  branches run one after the other with lanes masked off. Shuffles read another lane's register,
  so every lane named in the mask must reach them (`_sync` guarantees they meet there).
- `__shfl_xor_sync(mask, value, laneMask)` returns `value` from lane `my_lane ^ laneMask`.
  Because groups of 4 start at multiples of 4, xor with 1 or 2 only flips the low 2 bits, so
  partners never leave the group. Butterfly: both partners add, so all lanes end with the
  sum (vs `shfl_down`, where only lane 0 does). Same cost per step.
- Compiler vs restructuring: in straight-line code with no fences, the compiler hoists
  independent loads ahead of the math itself (checked: two source orders gave identical
  SASS). It can't move a load across `__syncthreads()`, and it can't fully unroll a loop
  with a runtime trip count. v1's per-token barriers made cross-token overlap illegal, so
  v2 needed new structure, not a smarter compiler.
- `#pragma unroll` with a compile-time trip count turns `q_reg[d]` into fixed registers.
  A runtime index (e.g. `q_reg[lane]`) forces the array into local memory.
- `__restrict__` promises no pointer aliasing, so the compiler can keep values in registers
  and reorder loads; `const` = read-only input.
- Sum of maxes vs max of sums: with a barrier every iteration, each iteration costs the
  slowest warp's time (Σ max); with one barrier at the end, the total costs the slowest
  warp's total (max Σ), which is never more (subadditivity of max), and is less whenever the
  straggler changes between iterations.
- General principle (transfers to TPU/Trainium/AMD): keep communication at the lowest level
  of the hierarchy that works (thread → warp → block → grid), and sync as rarely as possible.

### Benchmark fix: cold L2 (2026-12-05)

After M3, the timing table reported 122–146% of peak at B=8 and B=19: impossible for DRAM.
Cause: `time_ms` ran the kernel 100 times back to back on the same inputs, and when the case's
KV (14–50 MB) fits in the 4070 Super's 48 MB L2, repeat runs read it from L2. In the engine this
never happens: the 12 layers' pools total ~300 MB, so each layer's KV is evicted before it's
read again. Cold L2 is the realistic case.

Fix: before every timed call, flush L2, time each call with its own events, report the median.
- First attempt: flush by zeroing a 256 MB buffer. That made even the 176 MB case (too big for
  L2, so unaffected by warmth) drop from 91% to 76%: zeroing leaves L2 full of dirty lines that
  get written back to DRAM during the kernel, up to 48 MB of extra traffic.
- Final: flush by reading (`buf.sum()`) a 256 MB buffer; clean lines are evicted for free. Check:
  the 176 MB case reads 0.387 ms cold vs 0.389 ms warm, i.e. the flush adds no bias.
- Side effect: the PyTorch `ref` column now shows GPU time only. While the GPU is busy with the
  flush, the CPU queues the reference's several kernels ahead, so their launch overhead (which
  dominated the warm loop at small B: 0.11 ms) no longer shows. Single-kernel versions are
  unaffected.
- Lessons for the post: a number above the hardware roof is a measurement bug; caches make
  microbenchmarks lie unless they match the real access pattern; and the flush method itself
  can bias the result.

### v2 M3: V loop, one KV block per iteration (2026-12-05)

- Design (the user's): each thread keeps its one output dim (`tid`) and walks the sequence one
  KV block (16 tokens) per iteration, loading that dim for all 16 tokens (unrolled, 16
  independent loads), accumulating in a register. One block-table lookup per iteration.
- For each `d`, the 64 threads read one token's 64 contiguous dims: perfectly coalesced.
- No combine step: the V step reduces over tokens, not dims, so splitting along dims (the
  non-reduced axis) means every thread's accumulator is already final.
- Tail: loads of the last block's unused rows are safe (allocated memory); their scores aren't
  (`attn_scores` past `seq_len` is uninitialized shared memory), so the accumulate is guarded by
  `i + d < seq_len`. `V2_BLOCK_SIZE = 16` constant; the wrapper checks the pool's block size.
- Alternative I proposed and we dropped: reuse M1's layout (groups of 4 × 16 dims, 16 tokens per
  iteration). It splits the token sum across groups, so it needs a two-stage combine afterwards
  (xor 4/8/16 shuffles within each warp, shared memory + barrier across the 2 warps). Its only
  advantage: float4 loads become possible. Possible A/B later.

Prediction (mine): ~1.5–2× over M1 at B=1 (V loop guessed at 40–60% of M1's time, shrinking
5–10×), ~1.2–1.5× at B=4–8, ~1.05–1.15× near the roof, ~1.0–1.05× at B=32 800..1000.

Measured, cold L2, v1 / M1 (commit d9947d1, built side by side) / M3 in the same run:

| B | lens | KV MB | v1 ms | M1 ms | M1 GB/s | M3 ms | M3 GB/s | M3 % peak | M3/M1 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 6.3 | 0.531 | 0.155 | 41 | 0.070 | 90 | 18% | 2.22× |
| 4 | 100..400 | 6.3 | 0.178 | 0.058 | 110 | 0.029 | 220 | 44% | 2.01× |
| 8 | 100..400 | 15.4 | 0.200 | 0.069 | 224 | 0.040 | 385 | 76% | 1.72× |
| 8 | 800..1000 | 43.7 | 0.487 | 0.164 | 267 | 0.101 | 431 | 86% | 1.62× |
| 19 | 100..800 | 58.2 | 0.402 | 0.165 | 353 | 0.129 | 451 | 89% | 1.28× |
| 32 | 100..800 | 84.7 | 0.417 | 0.212 | 400 | 0.186 | 457 | 91% | 1.14× |
| 32 | 800..1000 | 175.9 | 0.601 | 0.387 | 454 | 0.376 | 468 | 93% | 1.03× |

v2 (M1 + M3) vs v1: 7.6× at B=1, 3.1× at B=19, 1.6× at B=32 800..1000.

Takeaways:
- The prediction held in shape and was a bit low at small B (2.2× vs 1.5–2× at B=1): the old V
  loop was a larger share of M1's time than guessed. Near the roof it was right: once the
  kernel is bandwidth-bound, fewer round trips buy nothing.
- B=8 and up is now at 76–93% of peak DRAM bandwidth, i.e. near the practical ceiling. At the
  engine's typical batch (~19) the kernel is essentially done; further gains there need fewer
  bytes (fp16/fp8 KV), not better code.
- B=1–4 is still far from the roof (18–44%): only 12–48 blocks for 56 SMs. That's what split-K
  addresses.
- Design principle: parallelize along axes that aren't reduced, and keep the reduced axis
  inside one thread. When that conflicts with coalescing (QKᵀ: dims are both the contiguous
  axis and the reduced one), a small thread group + shuffles is the compromise; in V they agree
  (dims are contiguous and not reduced), so the simple layout is also the fast one.

### Next

- M2: float4 loads in both loops (contiguous vs interleaved dim mapping and coalescing).
- M4: softmax cleanup (warp-shuffle reductions, divide once at the end).
- Sweep `GROUP_SIZE` 16/8/4/2/1 in QKᵀ (1 = one thread per token, no shuffles, worst coalescing:
  tokens in flight vs coalescing; outcome not obvious).
- Split-K (flash-decoding) for small B: B=1 has 12 blocks for 56 SMs.
- Wire v2 into `paged_kernel`, re-run the n200 sweep, profile one decode step (is the remaining
  step time launch/Python overhead? → CUDA graphs).

## Roadmap after step 5

- Step 6: prefix caching (chained block hashes, reference counts), with the `shared_prefix`
  workload and a no-sharing control.
- Bonus: CUDA graphs, fp16/fp8 KV, chunked prefill (preemption already exists, recompute style).
- Profiling phase: torch.profiler, Nsight Systems, Nsight Compute (roofline / speed of
  light). Idea: one stacked bar per engine for a decode step (launch overhead / GPU idle,
  weight GEMMs, attention math, KV scatter/gather, other).
- Metrics deep dive while writing: what each metric means and how it moved across steps.
- Final benchmarks possibly on GPT-2 large/XL in fp16 (GPT-2 small is overhead-bound below
  batch ~8). Possibly two posts: steps 0–3 and steps 4–6.

## Open gaps (to fill before the post)

- n200 runs exist only for steps 3–5. Steps 0–2 have n20 only (no_cache would take very long
  at n200). Either run serial_kv / static_b8 at n200 (at least rate inf and a few rates), or
  say in the post that the early steps were compared on n20.
- paged_kernel goodput is a lower bound (≥16): run traces at rates 20 / 24 / 32.
- Step 3's decode step (5.1 vs static's 4.5 ms) is attributed to the per-layer `.item()`
  sync, unverified; the profiling phase can confirm.
- v1 vs v2 end to end (n200) not yet measured.
- `BLOG_NOTES.md` itself is staged but not committed yet.

## Commits

| step | commit | date |
|---|---|---|
| GPT-2 loading for monkeypatching | 2ce75ec | 2026-10-07 |
| own attention module | 4ef3c1d | 2026-10-24 |
| engine interface + harness (gen_trace, bench, analyze) | 4190970 | 2026-10-28 |
| step 0 no_cache | 78763aa | 2026-11-07 |
| step 1 serial_kv | 8b81871 | 2026-11-18 |
| step 2 static_b8 | 85fc3f3 | 2026-11-21 |
| step 3 continuous_b8 | 1668048 | 2026-11-22 |
| step 4 paged | 8b88a16 | 2026-11-27 |
| step 5 kernel stub + build/test boilerplate | 5e2cf29 | 2026-12-02 |
| step 5 v1 complete + engine wiring + v2 M1 | d9947d1 | 2026-12-03 |

## Regenerating the tables

```
python3 analyze.py results/{no_cache,serial_kv,static_b8,continuous_b8,paged,paged_kernel}__mixed_n20_*.json \
    --ref results/no_cache__mixed_n20_seed0_rateinf.json     # (skips the harness-test `dummy` runs)
python3 analyze.py results/*__mixed_n200_*.json --ref results/continuous_b8__mixed_n200_seed0_rateinf.json
python3 check_paged_attention.py
```
