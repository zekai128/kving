"""Types shared by the server and every engine version.

Messages over ZMQ (pickled tuples):
    server -> engine:  ("add", Request)  |  ("abort", req_id)
    engine -> server:  ("ready", info)   |  ("outputs", list[StepOutput], stats)

Every engine version (engine/vN_*.py) defines a class `Engine` with:
    Engine()                         load the model, allocate whatever it needs
    add_request(req: Request)        queue a new request (don't run anything yet)
    abort(req_id: str)               drop a request; ignore ids it doesn't know (it may have just finished)
    has_work() -> bool               anything waiting or running?
    step() -> list[StepOutput]       one engine step: at most one new token per request
    stats() -> dict                  optional: num_running, num_waiting, kv_cache_usage, num_preemptions
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0  # 0 = greedy
    top_p: float = 1.0  # 1 = disabled
    top_k: int = 0  # 0 = disabled
    max_tokens: int = 16
    ignore_eos: bool = False


@dataclass(frozen=True)
class Request:
    req_id: str
    prompt_token_ids: list[int]
    params: SamplingParams
    arrival_time: float  # time.time() when the server received it


@dataclass(frozen=True)
class StepOutput:
    req_id: str
    token_id: int
    finished: bool
    finish_reason: str | None = None  # "stop" (EOS) or "length" (max_tokens / max_model_len)


@dataclass
class RequestState:
    """The engine's mutable view of a request."""

    req: Request
    output_token_ids: list[int] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return len(self.req.prompt_token_ids) + len(self.output_token_ids)

    def append(self, token_id: int, eos_ids: set[int], max_model_len: int) -> StepOutput:
        """Record a sampled token and decide whether the request is done."""
        self.output_token_ids.append(token_id)
        p = self.req.params
        reason = None
        if not p.ignore_eos and token_id in eos_ids:
            reason = "stop"
        elif len(self.output_token_ids) >= p.max_tokens or self.num_tokens >= max_model_len:
            reason = "length"
        return StepOutput(self.req.req_id, token_id, reason is not None, reason)
