"""Engine process: owns the GPU. Started by server.py, not by hand.

Loop: take whatever requests/aborts have arrived over ZMQ, run one engine.step(), send its outputs back.
When there's no work it blocks on the socket instead of spinning.

python -m engine.shell --version 1 --in-addr ipc://... --out-addr ipc://...
"""

import argparse
import importlib
import os
import pkgutil

import torch
import zmq

import engine


def load_engine_class(version: str | None, path: str | None):
    """--version N picks engine/vN_*.py; --engine module:Class overrides it (e.g. a test engine)."""
    if path:
        module, cls = path.split(":")
        return getattr(importlib.import_module(module), cls)
    names = [m.name for m in pkgutil.iter_modules(engine.__path__) if m.name.startswith(f"v{version}_")]
    assert len(names) == 1, f"expected one engine/v{version}_*.py, found {names}"
    return importlib.import_module(f"engine.{names[0]}").Engine


def handle(eng, msg) -> None:
    kind = msg[0]
    if kind == "add":
        eng.add_request(msg[1])
    elif kind == "abort":
        eng.abort(msg[1])
    else:
        raise ValueError(f"unknown message {kind!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version")
    ap.add_argument("--engine", help="module:Class, overrides --version")
    ap.add_argument("--in-addr", required=True)
    ap.add_argument("--out-addr", required=True)
    args = ap.parse_args()

    ctx = zmq.Context()
    inbox = ctx.socket(zmq.PULL)
    inbox.connect(args.in_addr)
    outbox = ctx.socket(zmq.PUSH)
    outbox.connect(args.out_addr)

    eng = load_engine_class(args.version, args.engine)()
    stats = getattr(eng, "stats", dict)
    parent = os.getppid()
    outbox.send_pyobj(("ready", {"version": args.version, "engine": type(eng).__module__}))

    with torch.inference_mode():
        while True:
            # Idle: wait for a message (waking every second to exit if the server died).
            while not eng.has_work():
                if inbox.poll(1000):
                    handle(eng, inbox.recv_pyobj())
                elif os.getppid() != parent:
                    return
            # Take everything else that has arrived; new requests join at this step boundary.
            while True:
                try:
                    msg = inbox.recv_pyobj(zmq.NOBLOCK)
                except zmq.Again:
                    break
                handle(eng, msg)
            # An abort may have emptied the engine; still report stats so the server sees it idle.
            outs = eng.step() if eng.has_work() else []
            outbox.send_pyobj(("outputs", outs, stats()))


if __name__ == "__main__":
    main()
