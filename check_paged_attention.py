"""Check the paged attention kernel against the PyTorch reference, then time both.

    python3 check_paged_attention.py
"""
import math
import random

import torch

from paged_attention_ext import paged_attention, paged_attention_ref

NUM_BLOCKS, BLOCK_SIZE, H, D = 2048, 16, 12, 64     # bigger than the engine's pool so timing cases fit
SCALE = 1.0 / math.sqrt(D)
TOL = 1e-4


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


def time_ms(fn, iters=100):
    for _ in range(10):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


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
        out = paged_attention(*args, SCALE)
        torch.cuda.synchronize()
        diff = (out - paged_attention_ref(*args, SCALE)).abs().max().item()
        ok = diff < TOL
        all_ok &= ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:32s} max abs diff {diff:.2e}")

    print("\ntiming, one layer's decode attention (ms):")
    for B, lo, hi in [(8, 100, 400), (19, 100, 800), (32, 100, 800)]:
        args = make_case([rng.randint(lo, hi) for _ in range(B)])
        t_ref = time_ms(lambda: paged_attention_ref(*args, SCALE))
        t_ker = time_ms(lambda: paged_attention(*args, SCALE))
        print(f"  B={B:2d} lens {lo}..{hi}: reference {t_ref:.3f}  kernel {t_ker:.3f}")

    print("\nALL OK" if all_ok else "\nSOME CASES FAILED")


if __name__ == "__main__":
    main()
