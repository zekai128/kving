import math
import torch
import torch.nn as nn


class ContinuousBatchKVAttention(nn.Module):
    """Drop-in replacement for HF's GPT2Attention for continuous batching with fixed slots.

    Step 3: the cache has max_batch rows ("slots"). Each slot holds one request for its whole
    life; a request starts at column 0 of its slot (no padding). Slots fill and free
    independently, so the rows in a decode batch are arbitrary (e.g. slots 0, 3, 5) and each
    row is at a different length.

    Extra kwargs (passed through model(...)):
        prefill:   True = prefill ONE new request (B == 1) into slot_ids[0], columns 0..T-1
                   False = decode one token for every row in the batch (T == 1)
        slot_ids:  [B] long, which cache row each batch row reads and writes
        cache_pos: decode only, [B] long, the column each row writes its new token to
                   (= that request's length so far - 1; also its true position)
    The engine owns slot_ids and cache_pos; attention is a pure computation.
    """

    GPT2_MAX_SEQ_LEN = 1024

    def __init__(self, orig, max_batch: int = 8):
        super().__init__()
        self.c_attn = orig.c_attn      # Conv1D 768 -> 2304 (fused Q, K, V)
        self.c_proj = orig.c_proj      # Conv1D 768 -> 768 (output projection)
        self.n_heads = orig.num_heads  # 12
        self.head_dim = orig.head_dim  # 64
        self.embed_dim = orig.embed_dim  # 768
        self.max_batch = max_batch
        device = orig.c_attn.weight.device

        # one row per slot                                               [max_batch, 12, 1024, 64]
        shape = (max_batch, self.n_heads, self.GPT2_MAX_SEQ_LEN, self.head_dim)
        self.k_cache = torch.zeros(shape, device=device)
        self.v_cache = torch.zeros(shape, device=device)

    def _split_heads(self, x, B, T):
        # [B, T, 768] -> [B, 12, T, 64]
        return x.reshape(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

    def _merge_heads(self, x, B, T):
        # [B, 12, T, 64] -> [B, T, 768]
        return x.permute(0, 2, 1, 3).reshape(B, T, self.embed_dim)

    def forward(self, hidden_states, prefill=False, slot_ids=None, cache_pos=None, **kwargs):
        # hidden_states: [B, T, 768], already passed through ln_1
        B, T, _ = hidden_states.shape

        q, k, v = self.c_attn(hidden_states).split(self.embed_dim, dim=2)   # each [B, T, 768]
        q = self._split_heads(q, B, T)                                      # each [B, 12, T, 64]
        k = self._split_heads(k, B, T)
        v = self._split_heads(v, B, T)

        if prefill:
            # B == 1: one new request, no padding

            # store the prompt's k, v in its slot, columns 0..T-1
            slot = slot_ids[0]
            self.k_cache[slot, :, :T, :] = k[0]
            self.v_cache[slot, :, :T, :] = v[0]

            # causal attention over the prompt's own k, v (nothing cached before it)
            attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # [1, 12, T, T]
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=hidden_states.device), diagonal=1)
            attn_scores = attn_scores.masked_fill(causal, torch.finfo(attn_scores.dtype).min)
            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_out = attn_weights @ v                                    # [1, 12, T, 64]
        else:
            # T == 1; every row has its own slot and its own column

            # scatter the new k, v: row b writes slot_ids[b], column cache_pos[b]
            # (the two [B] index tensors pair up element by element; result shape [B, 12, 64])
            self.k_cache[slot_ids, :, cache_pos, :] = k[:, :, 0, :]
            self.v_cache[slot_ids, :, cache_pos, :] = v[:, :, 0, :]

            # read each row's slot up to the longest row in the batch      [B, 12, max_len, 64]
            # (gather = copy; index and slice in one expression so only max_len columns are copied)
            max_len = cache_pos.max().item() + 1    # +1: include the newest column (slice end is exclusive)
            k_rows = self.k_cache[slot_ids, :, :max_len, :]
            v_rows = self.v_cache[slot_ids, :, :max_len, :]

            # scores = q @ k_rows^T / sqrt(head_dim)                    [B, 12, 1, max_len]
            attn_scores = (q @ k_rows.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # causal cutoff per row: mask columns past each row's newest token (beyond the
            # sequence, possibly stale K/V from the slot's previous request)   [B, max_len]
            cols = torch.arange(max_len, device=hidden_states.device)
            future = cols[None, :] > cache_pos[:, None]
            attn_scores = attn_scores.masked_fill(future[:, None, None, :], torch.finfo(attn_scores.dtype).min)

            # softmax, then weights @ v_rows                             [B, 12, 1, 64]
            attn_weights = torch.softmax(attn_scores, dim=-1)
            attn_out = attn_weights @ v_rows

        out = self.c_proj(self._merge_heads(attn_out, B, T))               # [B, T, 768]
        return out, None  # GPT2Block unpacks (attn_output, attn_weights)
