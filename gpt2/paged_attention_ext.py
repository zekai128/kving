"""Build/import the paged attention CUDA extension, plus a PyTorch reference.

    from paged_attention_ext import paged_attention, paged_attention_v2, paged_attention_ref

The first import compiles paged_attention.cu (~1 min); later imports reuse the cached build
unless the .cu file changed. Build dir: ~/.cache/torch_extensions/.
"""
import os

# Must be set before cpp_extension is imported. Torch is built with CUDA 13; the system nvcc
# is 12.0, so use the pip-installed CUDA 13 toolkit. 8.9 = RTX 4070 Super (Ada).
os.environ.setdefault("CUDA_HOME", os.path.expanduser("~/.local/lib/python3.12/site-packages/nvidia/cu13"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

import torch
from torch.utils.cpp_extension import load

_ext = load(
    name="paged_attention_cuda",     # module name of the built .so (must differ from this file's name)
    sources=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "paged_attention.cu")],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def paged_attention(q, k_pool, v_pool, block_tables, seq_lens, scale):
    """CUDA kernel. q [B, H, D]; pools [num_blocks, block_size, H, D]; block_tables [B, max_blocks]
    int64; seq_lens [B] int64 (= cache_pos + 1). Returns [B, H, D]."""
    return _ext.paged_attention(q, k_pool, v_pool, block_tables, seq_lens, scale)


def paged_attention_v2(q, k_pool, v_pool, block_tables, seq_lens, scale):
    """v2 kernel (step 5 optimizations). Same contract as paged_attention."""
    return _ext.paged_attention_v2(q, k_pool, v_pool, block_tables, seq_lens, scale)


def paged_attention_ref(q, k_pool, v_pool, block_tables, seq_lens, scale):
    """Same contract, in PyTorch: step 4's decode (gather, padded scores, cutoff mask, softmax, @ v)."""
    B, H, D = q.shape
    k_rows = k_pool[block_tables].reshape(B, -1, H, D).transpose(1, 2)    # [B, H, L, D]
    v_rows = v_pool[block_tables].reshape(B, -1, H, D).transpose(1, 2)
    L = k_rows.shape[2]
    scores = (q[:, :, None, :] @ k_rows.transpose(-2, -1)) * scale        # [B, H, 1, L]
    past_end = torch.arange(L, device=q.device)[None, :] >= seq_lens[:, None]   # [B, L]
    scores = scores.masked_fill(past_end[:, None, None, :], torch.finfo(scores.dtype).min)
    return (torch.softmax(scores, dim=-1) @ v_rows)[:, :, 0, :]           # [B, H, D]
