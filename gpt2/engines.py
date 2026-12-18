"""Engine interface shared by every kving engine, plus a dummy engine for testing the harness.

The harness (bench.py) drives an engine with exactly three calls:
    engine.add_request(req)   # a request has arrived
    engine.step()             # one iteration -> StepResult
    engine.has_work()         # anything waiting or running?
Every engine version (no cache, serial cache, batching, paging, ...) implements these.
"""
import time
from collections import deque
from dataclasses import dataclass, field
from attention import MyAttention
from serialpreallockvattention import SerialPreallocKVAttention
from staticbatchpreallockvattention import StaticBatchPreallocKVAttention
from continuousbatchkvattention import ContinuousBatchKVAttention
from pagedkvattention import PagedKVAttention

import torch


@dataclass
class Request:
    id: int
    prompt: list[int]       # prompt token ids
    output_len: int         # generate exactly this many tokens (greedy, ignore EOS)
    arrival: float          # seconds after the start of the run


@dataclass
class StepResult:
    tokens: list[tuple[int, int]]                       # (req_id, token) produced this step
    finished: list[int] = field(default_factory=list)   # req ids that completed this step
    admitted: list[int] = field(default_factory=list)   # req ids moved waiting -> running this step
    preempted: list[int] = field(default_factory=list)  # req ids moved running -> waiting this step
    num_prefill_tokens: int = 0     # prompt tokens processed this step
    num_decode_tokens: int = 0      # single-token decodes this step
    kv_tokens_used: int = 0         # tokens whose K/V are stored after this step
    kv_tokens_reserved: int = 0     # token capacity reserved for KV after this step


class Engine:
    """Base class. Subclasses implement the three methods below."""

    def add_request(self, req: Request) -> None:
        raise NotImplementedError

    def step(self) -> StepResult:
        """Run one iteration. Must not return until the step's tokens are known on the CPU."""
        raise NotImplementedError

    def has_work(self) -> bool:
        raise NotImplementedError


def load_model(name: str = "gpt2", device: str = "cuda"):
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(name).to(device)
    model.eval()
    return model


class DummyEngine(Engine):
    """Fake serial engine for testing the harness: no model, emits deterministic tokens.

    Serves one request at a time. Each step sleeps to imitate GPU time.
    """

    def __init__(self, step_time: float = 0.002, prefill_time_per_token: float = 0.00002):
        self.step_time = step_time
        self.prefill_time_per_token = prefill_time_per_token
        self.waiting: deque[Request] = deque()
        self.current: Request | None = None
        self.generated = 0

    def add_request(self, req):
        self.waiting.append(req)

    def has_work(self):
        return self.current is not None or bool(self.waiting)

    def step(self):
        result = StepResult(tokens=[])
        if self.current is None:
            self.current = self.waiting.popleft()
            self.generated = 0
            result.admitted.append(self.current.id)
            result.num_prefill_tokens = len(self.current.prompt)
            time.sleep(self.step_time + self.prefill_time_per_token * len(self.current.prompt))
        else:
            result.num_decode_tokens = 1
            time.sleep(self.step_time)

        req = self.current
        token = (req.id * 7919 + self.generated) % 50257
        result.tokens.append((req.id, token))
        self.generated += 1
        result.kv_tokens_used = len(req.prompt) + self.generated
        result.kv_tokens_reserved = result.kv_tokens_used

        if self.generated == req.output_len:
            result.finished.append(req.id)
            self.current = None
        return result

class NoCacheEngine(Engine):
    """Step 0 baseline: real GPT-2, serial, no KV cache.

    Every step reruns the model on prompt + all generated tokens and keeps only the last
    position's prediction. Greedy decoding, so its outputs are the correctness reference.
    """

    def __init__(self):
        self.model = load_model()
        self.waiting: deque[Request] = deque()
        self.current: Request | None = None
        self.generated: list[int] = []

    def add_request(self, req):
        self.waiting.append(req)

    def has_work(self):
        return self.current is not None or bool(self.waiting)

    @torch.no_grad()
    def step(self):
        result = StepResult(tokens=[])
        if self.current is None:
            self.current = self.waiting.popleft()
            self.generated = []
            result.admitted.append(self.current.id)

        req = self.current
        input_ids = torch.tensor([req.prompt + self.generated], dtype=torch.long,
                                 device=self.model.device)              # [1, T]
        logits = self.model(input_ids, use_cache=False).logits          # [1, T, 50257]
        token = logits[0, -1].argmax().item()                           # waits for the GPU

        self.generated.append(token)
        result.tokens.append((req.id, token))
        # No cache: every step processes the whole sequence, so all of it counts as prefill.
        result.num_prefill_tokens = input_ids.shape[1]

        if len(self.generated) == req.output_len:
            result.finished.append(req.id)
            self.current = None
        return result

def load_prealloc_kv_model(name: str = "gpt2", device: str = "cuda"):
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(name).to(device)
    model.eval()
    for block in model.transformer.h:
        block.attn = SerialPreallocKVAttention(block.attn)
    return model

class SerialPreallocKVCacheEngine(Engine):
    def __init__(self):
        self.model = load_prealloc_kv_model()
        self.waiting: deque[Request] = deque()
        self.current: Request | None = None
        self.generated: list[int] = []

    def add_request(self, req):
        self.waiting.append(req)

    def has_work(self):
        return self.current is not None or bool(self.waiting)

    @torch.no_grad()
    def step(self):
        result = StepResult(tokens=[])
        if self.current is None:
            self.current = self.waiting.popleft()
            self.generated = []
            result.admitted.append(self.current.id)

        req = self.current
        if not self.generated:
            prompt_ids = torch.tensor([req.prompt], dtype=torch.long,
                                 device=self.model.device)              # [1, T]
            logits = self.model(prompt_ids, prefill=True, use_cache=False).logits   # [1, T, 50257]
            token = logits[0, -1].argmax().item()                           # waits for the GPU

            self.generated.append(token)
            result.tokens.append((req.id, token))
            result.num_prefill_tokens = len(req.prompt)
        else:
            decode_id = torch.tensor([[self.generated[-1]]], dtype=torch.long,
                                      device=self.model.device)            # [1, 1]
            pos = len(req.prompt) + len(self.generated) - 1    # position of generated[-1] in the full sequence
            position_ids = torch.tensor([[pos]], dtype=torch.long, device=self.model.device)
            logits = self.model(decode_id, position_ids=position_ids, prefill=False, cache_pos=pos,
                                use_cache=False).logits                      # [1, 1, 50257]
            token = logits[0, -1].argmax().item()                           # waits for the GPU

            self.generated.append(token)
            result.tokens.append((req.id, token))
            result.num_decode_tokens = 1

        # positions with K/V in the cache: the prompt plus every generated token except the newest
        result.kv_tokens_used = len(req.prompt) + len(self.generated) - 1
        result.kv_tokens_reserved = 1024

        if len(self.generated) == req.output_len:
            result.finished.append(req.id)
            self.current = None
        return result


def load_static_batch_model(max_batch: int, name: str = "gpt2", device: str = "cuda"):
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(name).to(device)
    model.eval()
    for block in model.transformer.h:
        block.attn = StaticBatchPreallocKVAttention(block.attn, max_batch=max_batch)
    return model


class StaticBatchEngine(Engine):
    """Step 2: static batching. Take up to max_batch waiting requests, left-pad them into one
    batch, and run that batch until every request in it finishes. Only then admit the next batch.

    Rows whose request has finished keep running (their outputs are ignored) until the
    batch ends: that wasted work is what continuous batching (step 3) removes.
    """

    MAX_SEQ_LEN = 1024
    PAD_ID = 50256      # any valid token id; the mask stops anything attending to it

    def __init__(self, max_batch: int = 8):
        self.max_batch = max_batch
        self.model = load_static_batch_model(max_batch)
        self.device = self.model.device
        self.waiting: deque[Request] = deque()
        self.batch: list[Request] = []          # row i of the cache belongs to batch[i]
        self.generated: list[list[int]] = []    # generated[i]: tokens produced so far for batch[i]
        self.pad_len = None                     # [B] long, left-pad length of each row
        self.T = 0                              # padded prompt length = first decode column

    def add_request(self, req):
        self.waiting.append(req)

    def has_work(self):
        return bool(self.batch) or bool(self.waiting)

    def _live(self, i):
        return len(self.generated[i]) < self.batch[i].output_len

    @torch.no_grad()
    def step(self):
        result = StepResult(tokens=[])

        if not self.batch:
            # ---- admit a new batch and prefill it ----
            while self.waiting and len(self.batch) < self.max_batch:
                self.batch.append(self.waiting.popleft())
            self.generated = [[] for _ in self.batch]
            result.admitted = [r.id for r in self.batch]

            prompts = [r.prompt for r in self.batch]
            self.T = max(len(p) for p in prompts)
            assert self.T + max(r.output_len for r in self.batch) <= self.MAX_SEQ_LEN, "batch exceeds context"
            self.pad_len = torch.tensor([self.T - len(p) for p in prompts], dtype=torch.long, device=self.device)
            input_ids = torch.tensor([[self.PAD_ID] * (self.T - len(p)) + p for p in prompts],
                                     dtype=torch.long, device=self.device)                      # [B, T]
            position_ids = (torch.arange(self.T, device=self.device)[None, :]
                            - self.pad_len[:, None]).clamp(min=0)                               # [B, T]
            logits = self.model(input_ids, position_ids=position_ids, prefill=True,
                                pad_len=self.pad_len, use_cache=False).logits                   # [B, T, V]
            result.num_prefill_tokens = sum(len(p) for p in prompts)   # real tokens, padding not counted
        else:
            # ---- one decode step for every row (finished rows too; their output is ignored) ----
            g = len(self.generated[0])                   # every row has stepped the same number of times
            cache_pos = self.T + g - 1                   # column of the newest token, shared by all rows
            last = [gen[-1] for gen in self.generated]
            input_ids = torch.tensor(last, dtype=torch.long, device=self.device)[:, None]       # [B, 1]
            position_ids = (cache_pos - self.pad_len)[:, None]                                  # [B, 1]
            logits = self.model(input_ids, position_ids=position_ids, prefill=False,
                                cache_pos=cache_pos, pad_len=self.pad_len, use_cache=False).logits
            result.num_decode_tokens = sum(self._live(i) for i in range(len(self.batch)))

        next_tokens = logits[:, -1].argmax(-1).tolist()  # waits for the GPU
        for i, (req, token) in enumerate(zip(self.batch, next_tokens)):
            if not self._live(i):
                self.generated[i].append(token)          # keep lengths equal; not reported
                continue
            self.generated[i].append(token)
            result.tokens.append((req.id, token))
            if len(self.generated[i]) == req.output_len:
                result.finished.append(req.id)

        # KV actually used: real cached tokens of unfinished requests. Reserved: the whole buffer.
        result.kv_tokens_used = sum(len(r.prompt) + len(self.generated[i]) - 1
                                    for i, r in enumerate(self.batch) if self._live(i))
        result.kv_tokens_reserved = self.max_batch * self.MAX_SEQ_LEN

        if not any(self._live(i) for i in range(len(self.batch))):
            self.batch = []
        return result


def load_continuous_batch_model(max_batch: int, name: str = "gpt2", device: str = "cuda"):
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(name).to(device)
    model.eval()
    for block in model.transformer.h:
        block.attn = ContinuousBatchKVAttention(block.attn, max_batch=max_batch)
    return model


@dataclass
class Running:
    """A request occupying a slot. Length, cache_pos and "finished?" are derived from these two."""
    req: Request
    generated: list[int] = field(default_factory=list)   # tokens produced so far


class ContinuousBatchEngine(Engine):
    """Step 3: continuous batching with fixed slots (Orca-style iteration-level scheduling).

    Each of the max_batch cache rows is a slot. A finished request frees its slot at once;
    a waiting request takes a free slot on the next step. Each step is EITHER a prefill of one
    new request into a free slot, OR one decode token for every running request.
    """

    MAX_SEQ_LEN = 1024

    def __init__(self, max_batch: int = 8):
        self.max_batch = max_batch
        self.model = load_continuous_batch_model(max_batch)
        self.device = self.model.device
        self.waiting: deque[Request] = deque()

        # slot table: slots[s] is the request running in cache row s, or None if the slot is free
        self.slots: list[Running | None] = [None] * max_batch


    def add_request(self, req):
        self.waiting.append(req)

    def has_work(self):
        return any(r is not None for r in self.slots) or bool(self.waiting)

    @torch.no_grad()
    def step(self):
        result = StepResult(tokens=[])

        # prefill first: admit one newcomer per step while a slot is free and someone waits
        free = next((s for s, r in enumerate(self.slots) if r is None), None)
        if free is not None and self.waiting:
            self._prefill(free, self.waiting.popleft(), result)
        else:
            self._decode(result)

        # KV used: cached tokens of running requests (all but each one's newest token).
        # Reserved: the whole preallocated buffer.
        result.kv_tokens_used = sum(len(r.req.prompt) + len(r.generated) - 1
                                    for r in self.slots if r is not None)
        result.kv_tokens_reserved = self.max_batch * self.MAX_SEQ_LEN
        return result

    def _finish_if_done(self, slot: int, result: StepResult):
        r = self.slots[slot]
        if len(r.generated) == r.req.output_len:
            result.finished.append(r.req.id)
            self.slots[slot] = None             # the slot is free for the next step

    def _prefill(self, slot: int, req: Request, result: StepResult):
        """Run the prompt of `req` into `slot`; record its first token."""
        T = len(req.prompt)
        assert T + req.output_len <= self.MAX_SEQ_LEN, "request exceeds context"
        input_ids = torch.tensor([req.prompt], dtype=torch.long, device=self.device)     # [1, T]
        position_ids = torch.arange(T, device=self.device)[None, :]                       # [1, T]
        slot_ids = torch.tensor([slot], dtype=torch.long, device=self.device)             # [1]
        logits = self.model(input_ids, position_ids=position_ids, prefill=True,
                            slot_ids=slot_ids, use_cache=False).logits                     # [1, T, V]
        token = logits[0, -1].argmax().item()                                              # waits for the GPU

        self.slots[slot] = Running(req, [token])
        result.admitted.append(req.id)
        result.tokens.append((req.id, token))
        result.num_prefill_tokens = T
        self._finish_if_done(slot, result)      # output_len == 1 finishes on its prefill

    def _decode(self, result: StepResult):
        """One token for every running slot."""
        # TODO: build the batch from the occupied slots (keep the slot order; you need it below)
        #   slot_ids  [B]     long: which cache row each batch row uses
        #   cache_pos [B]     long: column of each row's newest token (see the invariant)
        #   input_ids [B, 1]  long: each row's newest token
        slot_ids = cache_pos = input_ids = None
        occupied = [i for i in range(len(self.slots)) if self.slots[i] is not None]   # CPU list, batch order
        slot_ids = torch.tensor(occupied, dtype=torch.long, device=self.device)
        cache_pos = torch.tensor([len(r.generated) + len(r.req.prompt) - 1 for r in self.slots if r is not None], dtype=torch.long, device=self.device)
        input_ids = torch.tensor([[r.generated[-1]] for r in self.slots if r is not None], dtype=torch.long, device=self.device)

        logits = self.model(input_ids, position_ids=cache_pos[:, None], prefill=False,
                            slot_ids=slot_ids, cache_pos=cache_pos, use_cache=False).logits  # [B, 1, V]
        next_tokens = logits[:, -1].argmax(-1).tolist()                                     # waits for the GPU

        # map each batch row's token back to its slot
        result.num_decode_tokens = len(next_tokens)
        for b, slot in enumerate(occupied):
            r = self.slots[slot]
            r.generated.append(next_tokens[b])
            result.tokens.append((r.req.id, next_tokens[b]))
            self._finish_if_done(slot, result)      # == output_len → report finished, free the slot



def load_paged_model(num_blocks: int, block_size: int, use_kernel: bool = False,
                     name: str = "gpt2", device: str = "cuda"):
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(name).to(device)
    model.eval()
    for block in model.transformer.h:
        block.attn = PagedKVAttention(block.attn, num_blocks=num_blocks, block_size=block_size,
                                      use_kernel=use_kernel)
    return model

@dataclass
class Seq:
    """One request's progress inside PagedEngine, from add_request to finish.

    Wraps the harness's Request (which stays untouched) with this engine's state.
    Lives in exactly one of waiting / running. In waiting <=> blocks == [].
    """
    req: Request
    generated: list[int] = field(default_factory=list)   # tokens produced so far; survives preemption
    blocks: list[int] = field(default_factory=list)      # this seq's block IDs, in position order

    def num_tokens(self) -> int:
        """prompt + generated."""
        return len(self.req.prompt) + len(self.generated)

class PagedEngine(Engine):
    """Step 4: continuous batching over a paged KV cache.

    KV memory is a shared pool of NUM_BLOCKS blocks of BLOCK_SIZE tokens (512 x 16 = 8192
    tokens, the same memory as step 3's 8 x 1024). Requests get blocks as they grow and
    return them when they finish; when the pool runs out, the newest running request is
    preempted (recompute style). Each step is EITHER a prefill of one request OR one decode
    token for every running request.
    """

    MAX_SEQ_LEN = 1024
    NUM_BLOCKS = 512
    BLOCK_SIZE = 16
    MAX_RUNNING = 32
    USE_KERNEL = False      # step 5 subclass flips this

    def __init__(self):
        self.model = load_paged_model(self.NUM_BLOCKS, self.BLOCK_SIZE, use_kernel=self.USE_KERNEL)
        self.device = self.model.device
        self.waiting: deque[Seq] = deque()

        # TODO: request and block bookkeeping
        self.running: list[Seq] = []                # admission order; newest is running[-1]
        self.free_blocks = [i for i in range(self.NUM_BLOCKS)]

    def add_request(self, req):
        self.waiting.append(Seq(req))

    def has_work(self):
        return bool(self.running) or bool(self.waiting)

    @torch.no_grad()
    def step(self):
        result = StepResult(tokens=[])

        # TODO
        # add request and prefill, if self.waiting is not empty, and there's enough space inside the cache to admit the new request.
        if self.waiting:
            blocks_needed = (self.waiting[0].num_tokens() + self.BLOCK_SIZE - 1) // self.BLOCK_SIZE
        # admit only if, after this prefill, every running seq (incl. the newcomer) could still
        # start a new block on the next decode without preempting anyone
        if (self.waiting and len(self.running) < self.MAX_RUNNING
                and len(self.free_blocks) - blocks_needed >= len(self.running) + 1):
            seq = self.waiting.popleft()
            T = seq.num_tokens()
            seq.blocks = [self.free_blocks.pop() for _ in range(blocks_needed)]
            self.running.append(seq)
            result.admitted.append(seq.req.id)
            # prefill seq (prompt + generated) into seq.blocks
            slot_mapping = [seq.blocks[i // self.BLOCK_SIZE] * self.BLOCK_SIZE + i % self.BLOCK_SIZE
                            for i in range(T)]
            slot_mapping = torch.tensor(slot_mapping, dtype=torch.long, device=self.device)
            input_ids = torch.tensor([seq.req.prompt + seq.generated], dtype=torch.long, device=self.device)
            position_ids = torch.arange(T, device=self.device)[None, :]                       # [1, T]
            logits = self.model(input_ids, position_ids=position_ids, slot_mapping=slot_mapping, prefill=True,
                                use_cache=False).logits                                        # [1, T, V]
            token = logits[0, -1].argmax().item()                                              # waits for the GPU

            seq.generated.append(token)
            result.tokens.append((seq.req.id, token))
            result.num_prefill_tokens = T
            if len(seq.generated) == seq.req.output_len:      # e.g. output_len == 1
                self._finish(seq, result)
        else:
            self._decode(result)

        # KV used: cached tokens of running seqs (all but each one's newest token).
        # Reserved: the whole pool.
        result.kv_tokens_used = sum(s.num_tokens() - 1 for s in self.running)
        result.kv_tokens_reserved = self.NUM_BLOCKS * self.BLOCK_SIZE
        return result

    def _finish(self, seq: Seq, result: StepResult):
        """Done: report it and return its blocks to the pool."""
        result.finished.append(seq.req.id)
        self.free_blocks.extend(seq.blocks)
        seq.blocks = []
        self.running.remove(seq)

    def _preempt(self, seq: Seq, result: StepResult):
        """Recompute-style preemption: drop its K/V, keep its tokens, put it back at the front
        of waiting. Re-admission prefills prompt + generated and continues where it left off.
        The caller has already removed seq from running."""
        self.free_blocks.extend(seq.blocks)
        seq.blocks = []
        self.waiting.appendleft(seq)    # several preemptions in one step: older ones end up in front
        result.preempted.append(seq.req.id)

    def _decode(self, result: StepResult):
        """One token for every running seq."""
        assert self.running, "a waiting request can't be admitted even into an empty pool"
        BS = self.BLOCK_SIZE

        # 1. growth: each seq writes its newest token at p = num_tokens() - 1. If p starts a block
        #    the seq doesn't have yet, give it one; out of blocks -> preempt the newest seq.
        #    Walk oldest first, so the victims (newest) are usually dropped before we reach them.
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            p = seq.num_tokens() - 1
            if p // BS == len(seq.blocks):
                while not self.free_blocks and self.running[-1] is not seq:
                    self._preempt(self.running.pop(), result)
                if not self.free_blocks:
                    # seq itself is the newest left; preempting it ends the walk (it was last)
                    assert len(self.running) > 1, "pool too small for a single request"
                    self._preempt(self.running.pop(), result)
                    break
                seq.blocks.append(self.free_blocks.pop())
            i += 1

        # 2. inputs from whatever is still running (batch order = running order)
        pos = [s.num_tokens() - 1 for s in self.running]                     # newest token's position
        input_ids = torch.tensor([[s.generated[-1]] for s in self.running], dtype=torch.long, device=self.device)   # [B, 1]
        cache_pos = torch.tensor(pos, dtype=torch.long, device=self.device)                                         # [B]
        slot_mapping = torch.tensor([s.blocks[p // BS] * BS + p % BS for s, p in zip(self.running, pos)],
                                    dtype=torch.long, device=self.device)                                           # [B]
        nb = max(len(s.blocks) for s in self.running)
        block_tables = torch.tensor([s.blocks + [0] * (nb - len(s.blocks)) for s in self.running],
                                    dtype=torch.long, device=self.device)                                           # [B, nb]

        # 3. forward, then record each row's token
        logits = self.model(input_ids, position_ids=cache_pos[:, None], prefill=False,
                            slot_mapping=slot_mapping, block_tables=block_tables, cache_pos=cache_pos,
                            use_cache=False).logits                                                     # [B, 1, V]
        next_tokens = logits[:, -1].argmax(-1).tolist()                                                 # waits for the GPU

        result.num_decode_tokens = len(next_tokens)
        for seq, token in zip(list(self.running), next_tokens):     # copy: _finish removes from running
            seq.generated.append(token)
            result.tokens.append((seq.req.id, token))
            if len(seq.generated) == seq.req.output_len:
                self._finish(seq, result)


class PagedKernelEngine(PagedEngine):
    """Step 5: PagedEngine, with decode attention done by the paged attention CUDA kernel
    (paged_attention.cu). Scheduling, blocks and prefill are unchanged."""
    USE_KERNEL = True


# name -> zero-argument constructor; add your engines here
ENGINES = {
    "dummy": DummyEngine,
    "no_cache": NoCacheEngine,
    "serial_kv": SerialPreallocKVCacheEngine,
    "static_b8": StaticBatchEngine,
    "continuous_b8": ContinuousBatchEngine,
    "paged": PagedEngine,
    "paged_kernel": PagedKernelEngine,
}
