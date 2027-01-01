"""OpenAI-compatible HTTP server: the part vllm bench serve talks to.

Starts the engine process, forwards every request to it over ZMQ the moment it arrives, and streams
tokens back as SSE chunks. It does no scheduling: the only per-request state is a queue that routes
the engine's outputs to the right HTTP stream, plus that stream's detokenizer.

    python server.py --version 1 [--port 8000]

Routes: POST /v1/completions (streaming or not), GET /v1/models, GET /health, GET /metrics,
POST /reset_prefix_cache (no-op until prefix caching exists).
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
import zmq
import zmq.asyncio
from fastapi import FastAPI, Request as HTTPRequest
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from engine.common import Request, SamplingParams, StepOutput

MODEL_ID = "Qwen/Qwen3-1.7B"


class Detokenizer:
    """Turns a growing list of token ids into text deltas without re-decoding the whole output.

    Each step decodes a small window (a few tokens of context plus the new ones) twice, with and
    without the new tokens, and emits the difference. A difference ending in U+FFFD is an incomplete
    multi-byte character (e.g. half an emoji): hold it back until a later token completes it.
    """

    def __init__(self, tok, prompt_ids: list[int], context: int = 5):
        self.tok = tok
        self.ids = list(prompt_ids[-context:])
        self.prefix = 0  # start of the decode window
        self.read = len(self.ids)  # everything before this has been emitted

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=True)
        after = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=True)
        if len(after) <= len(before) or after.endswith("\ufffd"):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return after[len(before):]


class State:
    """Everything the server process holds. Filled in by lifespan()."""

    tok = None
    max_model_len = 0
    proc: subprocess.Popen | None = None
    to_engine: zmq.asyncio.Socket | None = None
    from_engine: zmq.asyncio.Socket | None = None
    queues: dict[str, asyncio.Queue] = {}  # req_id -> that request's StepOutputs
    ready = asyncio.Event()
    dead = False
    engine_stats: dict = {}
    counters = {"prompt_tokens": 0, "generation_tokens": 0, "request_success": 0}


S = State()


async def route_outputs():
    """The router task: the only reader of the engine's socket. Hands each output to its request."""
    while True:
        msg = await S.from_engine.recv_pyobj()
        if msg[0] == "outputs":
            _, outs, S.engine_stats = msg
            for o in outs:
                q = S.queues.get(o.req_id)
                if q is not None:  # None: the client already went away
                    q.put_nowait(o)
        elif msg[0] == "ready":
            print(f"engine ready: {msg[1]}", flush=True)
            S.ready.set()


async def watch_engine():
    """If the engine process dies, fail every in-flight request instead of hanging them forever."""
    while S.proc.poll() is None:
        await asyncio.sleep(1)
    S.dead = True
    print(f"engine process exited with code {S.proc.returncode}", file=sys.stderr, flush=True)
    for q in S.queues.values():
        q.put_nowait(RuntimeError("engine process died"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    snap = Path(snapshot_download(MODEL_ID, local_files_only=True))
    S.tok = AutoTokenizer.from_pretrained(snap)
    S.max_model_len = json.loads((snap / "config.json").read_text())["max_position_embeddings"]

    # Sockets live in a private (0700) temp dir: they carry pickles, so no other user may connect.
    sock_dir = tempfile.mkdtemp(prefix="kving-")
    in_addr, out_addr = f"ipc://{sock_dir}/to_engine", f"ipc://{sock_dir}/from_engine"
    ctx = zmq.asyncio.Context()
    S.to_engine = ctx.socket(zmq.PUSH)
    S.to_engine.bind(in_addr)
    S.from_engine = ctx.socket(zmq.PULL)
    S.from_engine.bind(out_addr)

    cmd = [sys.executable, "-m", "engine.shell", "--in-addr", in_addr, "--out-addr", out_addr]
    cmd += ["--engine", app.state.args.engine] if app.state.args.engine else ["--version", app.state.args.version]
    S.proc = subprocess.Popen(cmd, cwd=Path(__file__).parent)
    tasks = [asyncio.create_task(route_outputs()), asyncio.create_task(watch_engine())]

    t0 = time.perf_counter()
    while not S.ready.is_set() and not S.dead:
        await asyncio.sleep(0.1)
    if S.ready.is_set():
        print(f"engine started in {time.perf_counter() - t0:.1f} s", flush=True)
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        S.proc.terminate()
        try:
            S.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            S.proc.kill()
        ctx.destroy(linger=0)
        for name in ("to_engine", "from_engine"):
            Path(sock_dir, name).unlink(missing_ok=True)
        os.rmdir(sock_dir)


app = FastAPI(lifespan=lifespan)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}}, status_code=status)


def parse_request(body: dict) -> tuple[list[int], SamplingParams] | JSONResponse:
    """Validate a /v1/completions body. Anything we don't implement is rejected, not ignored."""
    prompt = body.get("prompt")
    if isinstance(prompt, str):
        ids = S.tok(prompt).input_ids
    elif isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
        ids = prompt  # vllm bench serve sends token ids
    else:
        return error(400, "prompt must be a string or a list of token ids (batched prompts not supported)")
    if body.get("n", 1) != 1 or body.get("best_of", 1) not in (1, None):
        return error(400, "n and best_of must be 1")
    if body.get("logprobs") is not None or body.get("echo") or body.get("stop"):
        return error(400, "logprobs, echo and stop are not supported")
    for name in ("repetition_penalty",):
        if body.get(name, 1.0) != 1.0:
            return error(400, f"{name} is not supported")
    for name in ("presence_penalty", "frequency_penalty"):
        if body.get(name, 0.0) != 0.0:
            return error(400, f"{name} is not supported")

    params = SamplingParams(
        temperature=float(body.get("temperature", 1.0)),
        top_p=float(body.get("top_p", 1.0)),
        top_k=max(int(body.get("top_k", 0) or 0), 0),  # vLLM uses -1 for "disabled"
        max_tokens=int(body.get("max_tokens") or 16),
        ignore_eos=bool(body.get("ignore_eos", False)),
    )
    if params.temperature < 0 or not 0 < params.top_p <= 1 or params.max_tokens < 1:
        return error(400, "need temperature >= 0, 0 < top_p <= 1, max_tokens >= 1")
    if len(ids) + params.max_tokens > S.max_model_len:
        return error(400, f"prompt ({len(ids)}) + max_tokens ({params.max_tokens}) exceeds "
                          f"max_model_len ({S.max_model_len})")
    return ids, params


@app.post("/v1/completions")
async def completions(http_req: HTTPRequest):
    if S.dead or not S.ready.is_set():
        return error(503, "engine not running")
    body = await http_req.json()
    parsed = parse_request(body)
    if isinstance(parsed, JSONResponse):
        return parsed
    ids, params = parsed

    req_id = f"cmpl-{uuid.uuid4().hex}"
    S.queues[req_id] = asyncio.Queue()
    S.counters["prompt_tokens"] += len(ids)
    await S.to_engine.send_pyobj(("add", Request(req_id, ids, params, time.time())))

    model = body.get("model") or MODEL_ID
    gen = generate(req_id, ids, model)
    if body.get("stream"):
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return StreamingResponse(sse(gen, req_id, model, len(ids), include_usage), media_type="text/event-stream")
    return await collect(gen, req_id, model, len(ids))


async def generate(req_id: str, prompt_ids: list[int], model: str):
    """Yield (text_delta, StepOutput) per token. If the consumer stops early, tell the engine to abort."""
    q, detok, finished = S.queues[req_id], Detokenizer(S.tok, prompt_ids), False
    try:
        while not finished:
            o = await q.get()
            if isinstance(o, Exception):
                raise o
            S.counters["generation_tokens"] += 1
            finished = o.finished
            if finished:
                S.counters["request_success"] += 1
            yield detok.add(o.token_id), o
    finally:
        S.queues.pop(req_id, None)
        if not finished and not S.dead:
            # Client disconnected (or an error): free the request in the engine. Not awaited, because
            # this can run while the generator is being closed; the send is queued on the socket.
            S.to_engine.send_pyobj(("abort", req_id))


def chunk(req_id: str, model: str, created: int, choices: list, **extra) -> str:
    data = {"id": req_id, "object": "text_completion", "created": created, "model": model, "choices": choices}
    return f"data: {json.dumps(data | extra)}\n\n"


async def sse(gen, req_id: str, model: str, n_prompt: int, include_usage: bool):
    created, n = int(time.time()), 0
    try:
        async for text, o in gen:
            n += 1
            # One chunk per token, even if its text is empty (a held-back partial character, or EOS):
            # the client times inter-token latency from chunk arrivals.
            yield chunk(req_id, model, created, [{"index": 0, "text": text, "logprobs": None,
                                                  "finish_reason": o.finish_reason}])
    except RuntimeError as e:
        yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
    finally:
        await gen.aclose()  # if the client left mid-stream, this runs generate()'s abort now, not at GC
    if include_usage:
        usage = {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}
        yield chunk(req_id, model, created, [], usage=usage)
    yield "data: [DONE]\n\n"


async def collect(gen, req_id: str, model: str, n_prompt: int):
    text, n, reason = [], 0, None
    try:
        async for delta, o in gen:
            text.append(delta)
            n += 1
            reason = o.finish_reason
    except RuntimeError as e:
        return error(500, str(e))
    return {"id": req_id, "object": "text_completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "text": "".join(text), "logprobs": None, "finish_reason": reason}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "kving",
                                        "max_model_len": S.max_model_len}]}


@app.get("/health")
async def health():
    ok = S.ready.is_set() and not S.dead
    return PlainTextResponse("ok" if ok else "engine not running", status_code=200 if ok else 503)


@app.post("/reset_prefix_cache")
async def reset_prefix_cache():
    return PlainTextResponse("ok")  # nothing to reset until prefix caching exists


@app.get("/metrics")
async def metrics():
    """Prometheus text format; names mirror vLLM's so results/.../poll_metrics.py works on both."""
    st = S.engine_stats
    gauges = {
        "num_requests_running": st.get("num_running", len(S.queues)),
        "num_requests_waiting": st.get("num_waiting", 0),
        "kv_cache_usage_perc": st.get("kv_cache_usage", 0.0),
        "num_preemptions_total": st.get("num_preemptions", 0),
        "prompt_tokens_total": S.counters["prompt_tokens"],
        "generation_tokens_total": S.counters["generation_tokens"],
        "request_success_total": S.counters["request_success"],
    }
    return PlainTextResponse("".join(f"kving:{k} {v}\n" for k, v in gauges.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="1", help="engine version: runs engine/v{N}_*.py")
    ap.add_argument("--engine", help="module:Class, overrides --version (e.g. a test engine)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app.state.args = args
    # One worker: State lives in this process. No access log: it costs CPU per request.
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
