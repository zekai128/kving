"""Load Qwen3 weights from a local HF snapshot into our Qwen3 module.

load_qwen3() -> (model, cfg, snapshot_dir). The model is built directly on the GPU in bf16
(no CPU copy of the weights), then every checkpoint tensor is copied in by name with strict checks.
Smoke test from the repo root: python -m qwen3.loader
"""

import dataclasses
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from qwen3.model import Qwen3, Qwen3Config

MODEL_ID = "Qwen/Qwen3-1.7B"


def snapshot_path(model_id: str = MODEL_ID) -> Path:
    """Local snapshot dir for a model already in the HF cache (never downloads)."""
    return Path(snapshot_download(model_id, local_files_only=True))


def read_config(snap: Path) -> Qwen3Config:
    raw = json.loads((snap / "config.json").read_text())
    # Refuse checkpoints that use features this module doesn't implement.
    assert raw["model_type"] == "qwen3", raw["model_type"]
    assert not raw.get("attention_bias"), "attention_bias not implemented"
    assert raw.get("rope_scaling") is None, "rope_scaling not implemented"
    assert not raw.get("use_sliding_window"), "sliding window not implemented"
    assert raw.get("hidden_act") == "silu", raw.get("hidden_act")
    fields = {f.name for f in dataclasses.fields(Qwen3Config)}
    return Qwen3Config(**{k: v for k, v in raw.items() if k in fields})


@torch.no_grad()
def load_qwen3(model_id: str = MODEL_ID, device: str = "cuda") -> tuple[Qwen3, Qwen3Config, Path]:
    snap = snapshot_path(model_id)
    cfg = read_config(snap)

    # Build on the GPU in bf16. RotaryEmbedding builds its cos/sin tables explicitly in fp32.
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            model = Qwen3(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
    model.eval().requires_grad_(False)

    params = dict(model.named_parameters(remove_duplicate=False))  # includes the tied lm_head alias
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    missing = params.keys() - index.keys()
    unexpected = index.keys() - params.keys()
    assert not missing and not unexpected, f"missing={sorted(missing)} unexpected={sorted(unexpected)}"

    tied = cfg.tie_word_embeddings
    for shard in sorted(set(index.values())):
        with safe_open(snap / shard, framework="pt", device="cpu") as f:
            for name in f.keys():
                if tied and name == "lm_head.weight":
                    continue  # same tensor as embed_tokens.weight; verified below
                t = f.get_tensor(name)
                p = params[name]
                assert t.shape == p.shape, f"{name}: checkpoint {tuple(t.shape)} vs model {tuple(p.shape)}"
                assert t.dtype == p.dtype, f"{name}: checkpoint {t.dtype} vs model {p.dtype}"
                p.copy_(t)

    if tied:
        assert model.lm_head.weight is model.model.embed_tokens.weight
        shard = index["lm_head.weight"]
        with safe_open(snap / shard, framework="pt", device="cpu") as f:
            ckpt_head = f.get_tensor("lm_head.weight")
        assert torch.equal(ckpt_head, model.lm_head.weight.cpu()), "checkpoint lm_head differs from embed_tokens"

    devices = {t.device.type for t in [*model.parameters(), *model.buffers()]}
    assert devices == {torch.device(device).type}, f"tensors on {devices}"
    assert model.model.rotary_emb.cos.dtype == torch.float32
    return model, cfg, snap


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    model, cfg, snap = load_qwen3()
    torch.cuda.synchronize()
    print(f"loaded {snap.name[:12]} in {time.perf_counter() - t0:.1f} s, "
          f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated")
