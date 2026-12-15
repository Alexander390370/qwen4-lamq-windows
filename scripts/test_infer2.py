import os
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")

MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401

import torch
from runtime_cuda.qwen4.model import load_qwen4_cuda, stream_qwen4_cuda

model, tok = load_qwen4_cuda(MODEL, device="cuda", router_mode="stock")
print("loaded", flush=True)

msgs = [{"role": "user", "content": "用一句话介绍你自己。"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text)["input_ids"]
print("tokens:", len(ids), flush=True)

t0 = None
import time

t0 = time.time()
n = 0
buf = []
try:
    for piece in stream_qwen4_cuda(model, ids, max_tokens=32, temp=0.0, top_p=1.0, top_k=0):
        n += 1
        if isinstance(piece, str):
            buf.append(piece)
        else:
            buf.append(tok.decode([piece]))
        print(buf[-1], end="", flush=True)
except Exception:
    print("\n===== TRACEBACK =====", flush=True)
    print(traceback.format_exc(), flush=True)
    e = sys.exc_info()[1]
    depth = 0
    while e is not None and depth < 8:
        print(f"--- cause {depth}: {type(e).__name__}: {e}", flush=True)
        e = e.__cause__
        depth += 1

el = time.time() - t0
print(f"\n--- {n} tokens in {el:.1f}s = {n/el:.2f} tok/s", flush=True)
model.close()
