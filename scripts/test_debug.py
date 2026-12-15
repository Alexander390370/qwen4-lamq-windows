"""Pinpoint the exact frame raising AttributeError('str' object has no attribute 'type')."""


import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")


MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401

import traceback

import torch
from runtime_cuda.qwen4.model import load_qwen4_cuda, stream_qwen4_cuda

model, tok = load_qwen4_cuda(MODEL, device="cuda", router_mode="stock")
print("loaded", flush=True)

text = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
ids = tok(text)["input_ids"]

try:
    list(stream_qwen4_cuda(model, ids, max_tokens=4, temp=0.0, top_p=1.0, top_k=0))
except Exception as exc:
    # Walk the cause chain and dump the innermost frames
    e = exc
    chain = []
    while e is not None:
        chain.append(e)
        e = e.__cause__
    inner = chain[-1]
    print("\n===== INNERMOST:", type(inner).__name__, "=====", flush=True)
    tb = inner.__traceback__
    frames = []
    while tb is not None:
        frames.append(tb)
        tb = tb.tb_next
    for fr in frames[-8:]:
        fn = fr.tb_frame.f_code.co_filename
        name = fr.tb_frame.f_code.co_name
        line = fr.tb_lineno
        print(f"  {fn}:{line} in {name}()", flush=True)
        src = fr.tb_frame.f_globals.get("__loader__")
    # Print source of the last frame
    if frames:
        last = frames[-1]
        import linecache

        fn = last.tb_frame.f_code.co_filename
        ln = last.tb_lineno
        print(f"\n--- source around {fn}:{ln} ---", flush=True)
        for i in range(max(1, ln - 4), ln + 3):
            print(f"{i}: {linecache.getline(fn, i).rstrip()}", flush=True)
        print("\n--- locals ---", flush=True)
        for k, v in last.tb_frame.f_locals.items():
            print(f"  {k} = {type(v).__name__} {repr(v)[:120]}", flush=True)

model.close()
