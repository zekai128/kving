import math
import torch
import torch.nn as nn


class PagedKVAttention(nn.Module):
    """Drop-in replacement for HF's GPT2Attention with a paged KV cache.

    Step 4: instead of one fixed 1024-column row per request, every layer has one shared pool
    of fixed-size blocks (block_size tokens each). A request's K/V lives in whatever blocks
    the engine gave it, listed in order in its block table. Blocks need not be contiguous.

    Extra kwargs (passed through model(...)):
        prefill:      True = prefill ONE request (B == 1): its prompt (+ any tokens generated
                      before a preemption), positions 0..T-1
                      False = decode one token for every row in the batch (T == 1)
        slot_mapping: [num_new_tokens] long, where each NEW token's K/V goes in the pool
        block_tables: decode only, [B, max_blocks] long, each row's block IDs in order
                      (padded; the padding is hidden by the mask)
        cache_pos:    decode only, [B] long, position of each row's newest token
    The engine owns the block tables; attention is a pure computation.
    """

    def __init__(self, orig, num_blocks: int = 512, block_size: int = 16, use_kernel: bool = False):
        super().__init__()
        self.c_attn = orig.c_attn      # Conv1D 768 -> 2304 (fused Q, K, V)
        self.c_proj = orig.c_proj      # Conv1D 768 -> 768 (output projection)
        self.n_heads = orig.num_heads  # 12
        self.head_dim = orig.head_dim  # 64
        self.embed_dim = orig.embed_dim  # 768
        self.num_blocks = num_blocks
        self.block_size = block_size
        device = orig.c_attn.weight.device

        # TODO: allocate the K and V block pools
        shape = (num_blocks, block_size, self.n_heads, self.head_dim)
        self.k_pool = torch.zeros(shape, device=device)
        self.v_pool = torch.zeros(shape, device=device)

        # Step 5: decode attention with the CUDA kernel instead of gather + mask + softmax.
        # Imported here so engines that don't use it never build the extension.
        self.kernel = None
        if use_kernel:
            from paged_attention_ext import paged_attention
            self.kernel = paged_attention

    def _split_heads(self, x, B, T):
        # [B, T, 768] -> [B, 12, T, 64]
        return x.reshape(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

    def _merge_heads(self, x, B, T):
        # [B, 12, T, 64] -> [B, T, 768]
        return x.permute(0, 2, 1, 3).reshape(B, T, self.embed_dim)

    def forward(self, hidden_states, prefill=False, slot_mapping=None, block_tables=None,
                cache_pos=None, **kwargs):
        # hidden_states: [B, T, 768], already passed through ln_1
        B, T, _ = hidden_states.shape

        q, k, v = self.c_attn(hidden_states).split(self.embed_dim, dim=2)   # each [B, T, 768]
        q = self._split_heads(q, B, T)                                      # each [B, 12, T, 64]
        k = self._split_heads(k, B, T)
        v = self._split_heads(v, B, T)

        if prefill:
            # B == 1: one request, nothing cached before it

            # write the T new k, v into the pool: position i -> flat token slot slot_mapping[i]
            # flat view [num_blocks*16, 12, 64] shares memory with the pool, so this writes through
            # k[0]: [12, T, 64] -> transpose -> [T, 12, 64], one row per token
            self.k_pool.view(-1, self.n_heads, self.head_dim)[slot_mapping] = k[0].transpose(0, 1)
            self.v_pool.view(-1, self.n_heads, self.head_dim)[slot_mapping] = v[0].transpose(0, 1)

            # causal attention over the request's own k, v (same as step 3)
            attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # [1, 12, T, T]
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=hidden_states.device), diagonal=1)
            attn_scores = attn_scores.masked_fill(causal, torch.finfo(attn_scores.dtype).min)
            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_out = attn_weights @ v                                    # [1, 12, T, 64]
        else:
            # T == 1; every row has its own blocks and its own length

            # write each row's new k, v into the pool: row b -> flat token slot slot_mapping[b]
            # k[:, :, 0, :]: drop the T == 1 dim -> [B, 12, 64], one row per new token
            self.k_pool.view(-1, self.n_heads, self.head_dim)[slot_mapping] = k[:, :, 0, :]
            self.v_pool.view(-1, self.n_heads, self.head_dim)[slot_mapping] = v[:, :, 0, :]

            if self.kernel is not None:
                # reads K/V straight from the pools through block_tables; no gather, no padding
                seq_lens = cache_pos + 1                                       # tokens cached per row, incl. the new one
                attn_out = self.kernel(q[:, :, 0, :].contiguous(), self.k_pool, self.v_pool,
                                       block_tables, seq_lens, 1.0 / math.sqrt(self.head_dim))   # [B, 12, 64]
                out = self.c_proj(self._merge_heads(attn_out[:, :, None, :], B, T))
                return out, None

            # gather each row's blocks into a padded rectangle (copy)
            #   pool[block_tables]  [B, nb, 16, 12, 64]  each block ID -> its whole block
            #   reshape             [B, L, 12, 64]       blocks end to end -> positions (L = nb*16)
            #   transpose           [B, 12, L, 64]
            k_rows = self.k_pool[block_tables].reshape(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
            v_rows = self.v_pool[block_tables].reshape(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
            L = k_rows.shape[2]

            # scores = q @ k_rows^T / sqrt(head_dim)                    [B, 12, 1, L]
            attn_scores = (q @ k_rows.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # per-row cutoff: hide columns past each row's newest token (the unused tail of its
            # last block, and whole padding blocks)                     [B, L]
            cols = torch.arange(L, device=hidden_states.device)
            future = cols[None, :] > cache_pos[:, None]
            attn_scores = attn_scores.masked_fill(future[:, None, None, :], torch.finfo(attn_scores.dtype).min)

            # softmax, then weights @ v_rows                             [B, 12, 1, 64]
            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_out = attn_weights @ v_rows

        out = self.c_proj(self._merge_heads(attn_out, B, T))               # [B, T, 768]
        return out, None  # GPT2Block unpacks (attn_output, attn_weights)
