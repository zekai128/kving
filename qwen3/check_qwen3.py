"""Correctness gate: our Qwen3 vs HF transformers' Qwen3ForCausalLM, both bf16 on the GPU.

1. Teacher-forced logits: one forward over each prompt, compare logits at every position.
2. Greedy generation: our full-recompute loop vs HF generate(); at the first divergence,
   check whether it happened at a near-tie (bf16 noise) or a real disagreement (a bug).

Our attention is forced onto the Flash SDPA backend. Run from the repo root: python -m qwen3.check_qwen3
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import inspect

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen3.loader import load_qwen3

# Two candidates whose logits are within this gap count as a near-tie: bf16 noise may flip them.
# Calibrated 2026-12-31 against an fp32 HF reference on the 4096-token prompt: HF bf16 alone
# disagrees with fp32 at gaps up to 0.50 (ours: 0.40), so ours-vs-HF-bf16 can reach ~0.9.
NEAR_TIE = 1.0


def build_prompts(tok, long_tokens: int) -> dict[str, list[int]]:
    chat = tok.apply_chat_template(
        [{"role": "user", "content": "Explain in a few sentences why the sky is blue."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    # A long natural prompt to exercise RoPE at larger positions: some real Python source.
    import transformers.models.qwen3.modeling_qwen3 as src
    long_text = inspect.getsource(src) * 4
    return {
        "plain": tok("The capital of France is", add_special_tokens=False).input_ids,
        "chat": tok(chat, add_special_tokens=False).input_ids,
        f"long{long_tokens}": tok(long_text, add_special_tokens=False).input_ids[:long_tokens],
    }


@torch.inference_mode()
def ours_hidden(model, ids: torch.Tensor) -> torch.Tensor:
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return model.model(ids, torch.arange(len(ids), device=ids.device))


@torch.inference_mode()
def hf_hidden(hf, ids: torch.Tensor) -> torch.Tensor:
    return hf.model(input_ids=ids[None]).last_hidden_state[0]


@torch.inference_mode()
def compare_logits(model, hf, ids: torch.Tensor, chunk: int = 512) -> bool:
    """Compare logits at every position (in chunks: full fp32 logits are T x 152k x 4 bytes)."""
    h_ours, h_hf = ours_hidden(model, ids), hf_hidden(hf, ids)
    T = len(ids)
    max_diff, sum_diff, agree, real_mismatch = 0.0, 0.0, 0, 0
    worst_gap = 0.0
    for s in range(0, T, chunk):
        a = model.lm_head(h_ours[s:s + chunk]).float()
        b = hf.lm_head(h_hf[s:s + chunk]).float()
        d = (a - b).abs()
        max_diff = max(max_diff, d.max().item())
        sum_diff += d.mean(dim=-1).sum().item()
        ta, tb = a.argmax(-1), b.argmax(-1)
        same = ta == tb
        agree += same.sum().item()
        # For disagreements: gap in HF's logits between HF's top-1 and our top-1.
        rows = (~same).nonzero().flatten()
        if len(rows):
            gaps = b[rows, tb[rows]] - b[rows, ta[rows]]
            worst_gap = max(worst_gap, gaps.max().item())
            real_mismatch += (gaps > NEAR_TIE).sum().item()
    ok = real_mismatch == 0
    print(f"  logits: T={T}  max|diff|={max_diff:.3f}  mean|diff|={sum_diff / T:.4f}  "
          f"top-1 agree={agree}/{T} ({100 * agree / T:.2f}%)  worst disagreement gap={worst_gap:.3f}  "
          f"{'OK' if ok else f'FAIL ({real_mismatch} non-near-tie mismatches)'}")
    return ok


@torch.inference_mode()
def compare_greedy(model, hf, tok, ids: list[int], n_new: int) -> bool:
    eos = set(hf.generation_config.eos_token_id)
    # HF reference (uses its own KV cache; that's fine for a reference).
    out = hf.generate(
        torch.tensor([ids], device="cuda"), max_new_tokens=n_new, do_sample=False,
        temperature=None, top_p=None, top_k=None,
    )[0, len(ids):].tolist()

    # Ours: naive loop, full recompute every step.
    seq, ours = list(ids), []
    for _ in range(n_new):
        x = torch.tensor(seq, device="cuda")
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            logits = model(x, torch.arange(len(seq), device="cuda"))[0]
        t = logits.argmax().item()
        ours.append(t)
        seq.append(t)
        if t in eos:
            break

    n = min(len(ours), len(out))
    first = next((i for i in range(n) if ours[i] != out[i]), None)
    if first is None:
        same_len = len(ours) == len(out)
        print(f"  greedy: {n} tokens identical{'' if same_len else f' (lengths {len(ours)} vs {len(out)})'}  OK")
        print(f"    {tok.decode(ours[:60])!r}")
        return same_len
    # Diverged: was it a near-tie at that step? Look at both models' logits on the shared prefix.
    prefix = torch.tensor(ids + out[:first], device="cuda")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        lo = model(prefix, torch.arange(len(prefix), device="cuda"))[0]
    lh = hf(input_ids=prefix[None]).logits[0, -1].float()
    a, b = ours[first], out[first]
    gap_ours, gap_hf = (lo[a] - lo[b]).item(), (lh[b] - lh[a]).item()
    ok = max(gap_ours, gap_hf) <= NEAR_TIE
    print(f"  greedy: diverged at token {first}/{n}: ours {tok.decode([a])!r} vs HF {tok.decode([b])!r}; "
          f"gap ours={gap_ours:.3f} HF={gap_hf:.3f}  {'OK (near-tie)' if ok else 'FAIL'}")
    print(f"    shared prefix: {tok.decode(out[:first])[-120:]!r}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, default=4096, help="length of the long prompt in tokens")
    ap.add_argument("--new", type=int, default=128, help="greedy tokens to generate per prompt")
    args = ap.parse_args()

    model, cfg, snap = load_qwen3()
    tok = AutoTokenizer.from_pretrained(snap)
    hf = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16, attn_implementation="sdpa")
    hf = hf.to("cuda").eval()

    prompts = build_prompts(tok, args.long)
    ok = True
    for name, ids in prompts.items():
        print(f"[{name}] {len(ids)} prompt tokens")
        ok &= compare_logits(model, hf, torch.tensor(ids, device="cuda"))
        if not name.startswith("long"):
            ok &= compare_greedy(model, hf, tok, ids, args.new)
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
