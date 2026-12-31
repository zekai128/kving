"""Qwen3 dense model (Qwen3-1.7B), inference only.

Parameter names match the HF checkpoint so the loader is a straight name-to-name copy.
forward(input_ids [T], positions [T]) -> logits [1, vocab] (fp32, last position only).
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Qwen3Config:
    # Field names match config.json.
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True


# PyTorch's built-in: normalizes over the last dim and scales by `weight` (same name as the checkpoint).
RMSNorm = nn.RMSNorm


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_positions: int, theta: float):
        super().__init__()
        # theta_i = theta^(-2i/d) for pair i = 0..d/2-1. fp32 throughout: bf16 angles are badly wrong at large p.
        inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # [d/2]
        p = torch.arange(max_positions, dtype=torch.float32)
        angles = torch.outer(p, inv_freq)  # [P, d/2]: angle of pair i at position p
        angles = torch.cat([angles, angles], dim=-1)  # [P, d]: dims i and i+d/2 share an angle (rotate_half)
        cos, sin = angles.cos(), angles.sin()
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
        # q: [T, n_heads, head_dim], k: [T, n_kv_heads, head_dim]. Returns rotated (q, k).
        half = q.shape[-1] // 2
        # Both halves of the tables hold the same angles, so the first half is enough.
        # [T, head_dim/2] -> [T, 1, head_dim/2]: broadcasts over heads.
        poscos = self.cos[positions, :half].unsqueeze(1)
        possin = self.sin[positions, :half].unsqueeze(1)

        def rotate(v: torch.Tensor) -> torch.Tensor:
            # Pair i is (x, y) = (v[i], v[i + half]); rotate it counterclockwise by its angle, in fp32.
            x = v[..., :half].float()
            y = v[..., half:].float()
            newx = x * poscos - y * possin
            newy = x * possin + y * poscos
            return torch.cat([newx, newy], dim=-1).to(v.dtype)

        return rotate(q), rotate(k)


class Attention(nn.Module):
    """The attention boundary: this is the part that later gains a KV cache and kernels."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q: [T, n_heads, head_dim], k/v: [T, n_kv_heads, head_dim] -> [T, n_heads, head_dim]
        # SDPA wants [B, heads, T, head_dim]: one sequence, so B = 1.
        k = k.transpose(0,1).unsqueeze(0)
        q = q.transpose(0,1).unsqueeze(0)
        v = v.transpose(0,1).unsqueeze(0)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return o.squeeze(0).transpose(0, 1)  # [1, heads, T, head_dim] -> [T, heads, head_dim]


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config, rope: RotaryEmbedding):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        q_size = self.n_heads * self.head_dim
        kv_size = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, q_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_size, bias=False)
        self.o_proj = nn.Linear(q_size, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.rope = [rope]  # in a list so it isn't registered 28 times as a submodule
        self.attn = Attention()

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # x: [T, hidden] -> [T, hidden]
        T = x.shape[0]
        q = self.q_proj(x).view(T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(T, self.n_kv_heads, self.head_dim)
        q, k = self.q_norm(q), self.k_norm(k)  # per-head RMSNorm; v is not normed
        q, k = self.rope[0](positions, q, k)   # v is not rotated
        o = self.attn(q, k, v)                 # [T, n_heads, head_dim], not contiguous
        return self.o_proj(o.reshape(T, -1))


class Qwen3MLP(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3Config, rope: RotaryEmbedding):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(cfg, rope)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = Qwen3MLP(cfg)

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm: each block sees a normed copy; the residual stream itself is only ever added to.
        x = x + self.self_attn(positions, self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(cfg, self.rotary_emb) for _ in range(cfg.num_hidden_layers)
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # [T] -> final hidden states [T, hidden]
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(positions, x)
        return self.norm(x)


class Qwen3(nn.Module):
    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # Logits for the last position only, as fp32 [1, vocab]; [-1:] keeps the row dim.
        h = self.model(input_ids, positions)
        return self.lm_head(h[-1:]).float()


if __name__ == "__main__":
    # Sanity check with random weights (no checkpoint needed).
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        m = Qwen3(Qwen3Config())
    n = sum(p.numel() for p in m.parameters())
    print(f"params: {n:,} (expected 1,720,574,976)")
    T = 300
    ids = torch.randint(0, m.cfg.vocab_size, (T,), device="cuda")
    logits = m(ids, torch.arange(T, device="cuda"))
    print("logits", tuple(logits.shape), logits.dtype, "nan:", logits.isnan().any().item())
    print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
