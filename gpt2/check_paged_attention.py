"""Check the paged attention kernel against the PyTorch reference, then time both.

    python3 check_paged_attention.py
"""
import math
import random

import torch

from paged_attention_ext import paged_attention, paged_attention_v2, paged_attention_ref

KERNELS = {"v1": paged_attention, "v2": paged_attention_v2}

NUM_BLOCKS, BLOCK_SIZE, H, D = 2048, 16, 12, 64     # bigger than the engine's pool so timing cases fit
SCALE = 1.0 / math.sqrt(D)
TOL = 1e-4
PEAK_GBS = 504     # RTX 4070 Super: 192-bit GDDR6X at 21 Gb/s


def make_case(seq_lens, seed=0):
    """Random pools and q; each row gets distinct, shuffled (non-contiguous) blocks."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rng = random.Random(seed)
    k_pool = torch.randn(NUM_BLOCKS, BLOCK_SIZE, H, D, device="cuda", generator=g)
    v_pool = torch.randn(NUM_BLOCKS, BLOCK_SIZE, H, D, device="cuda", generator=g)
    q = torch.randn(len(seq_lens), H, D, device="cuda", generator=g)

    free = list(range(NUM_BLOCKS))
    rng.shuffle(free)
    tables = []
    for n in seq_lens:
        nb = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        assert nb <= len(free), "case needs more blocks than the pool has"
        tables.append([free.pop() for _ in range(nb)])
    max_blocks = max(len(t) for t in tables)
    block_tables = torch.tensor([t + [0] * (max_blocks - len(t)) for t in tables], dtype=torch.long, device="cuda")
    lens = torch.tensor(seq_lens, dtype=torch.long, device="cuda")
    return q, k_pool, v_pool, block_tables, lens


_L2_FLUSH = None


def time_ms(fn, iters=100):
    """Median time of one call with a cold L2. The 4070 Super's L2 is 48 MB: timing the same
    inputs back to back would serve small cases from L2 and report more than DRAM bandwidth
    (we saw 146% of peak). In the engine each layer's KV is evicted by the other 11 layers'
    before it's read again, so cold L2 is the realistic case. Reading a 256 MB buffer before
    each call flushes L2 (a read, not a write: a zeroing flush leaves 48 MB of dirty lines that
    get written back during the kernel and slow it down). Per-call events keep the flush out of
    the measurement."""
    global _L2_FLUSH
    if _L2_FLUSH is None:
        _L2_FLUSH = torch.ones(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
    for _ in range(10):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        _L2_FLUSH.sum()
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in zip(starts, ends))[iters // 2]


def main():
    rng = random.Random(0)
    cases = {
        "len 1": [1],
        "len 15, 16, 17 (block edges)": [15, 16, 17],
        "len 1024 (full context)": [1024],
        "mixed short + long": [3, 1000, 40, 17, 256],
        "batch 32, random 1..400": [rng.randint(1, 400) for _ in range(32)],
    }
    all_ok = True
    for name, lens in cases.items():
        args = make_case(lens)
        ref = paged_attention_ref(*args, SCALE)
        for kname, kernel in KERNELS.items():
            out = kernel(*args, SCALE)
            torch.cuda.synchronize()
            diff = (out - ref).abs().max().item()
            ok = diff < TOL
            all_ok &= ok
            print(f"{'OK  ' if ok else 'FAIL'} {kname} {name:32s} max abs diff {diff:.2e}")

    # Bandwidth: the kernel must read every cached K and V row once (plus q, out, block tables,
    # which are tiny). bytes / time = achieved bandwidth; compare with the GPU's peak.
    print(f"\ntiming, one layer's decode attention (peak DRAM bandwidth {PEAK_GBS} GB/s):")
    print(f"  {'B':>3} {'lens':>10} {'KV MB':>7} {'ref ms':>8} {'v1 ms':>7} {'v1 GB/s':>8} {'v2 ms':>7} {'v2 GB/s':>8} {'v2 %peak':>9} {'v2/v1':>6}")
    for B, lo, hi in [(1, 1024, 1024), (4, 100, 400), (8, 100, 400), (8, 800, 1000),
                      (19, 100, 800), (32, 100, 800), (32, 800, 1000)]:
        lens = [rng.randint(lo, hi) for _ in range(B)]
        args = make_case(lens)
        t_ref = time_ms(lambda: paged_attention_ref(*args, SCALE))
        t1 = time_ms(lambda: paged_attention(*args, SCALE))
        t2 = time_ms(lambda: paged_attention_v2(*args, SCALE))
        kv_bytes = sum(lens) * H * D * 4 * 2                  # K and V, fp32
        gbs1 = kv_bytes / (t1 * 1e-3) / 1e9
        gbs2 = kv_bytes / (t2 * 1e-3) / 1e9
        print(f"  {B:3d} {f'{lo}..{hi}':>10} {kv_bytes / 1e6:7.1f} {t_ref:8.3f} {t1:7.3f} {gbs1:8.0f} "
              f"{t2:7.3f} {gbs2:8.0f} {100 * gbs2 / PEAK_GBS:8.0f}% {t1 / t2:5.2f}x")

    print("\nALL OK" if all_ok else "\nSOME CASES FAILED")


if __name__ == "__main__":
    main()
