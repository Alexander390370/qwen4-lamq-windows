import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")

import traceback

MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401

import torch
from runtime_cuda.qwen4.model import load_qwen4_cuda

model, tok = load_qwen4_cuda(MODEL, device="cuda", router_mode="stock")
print("loaded", flush=True)

msgs = [{"role": "user", "content": "你好"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text)["input_ids"]
print("tokens:", len(ids), flush=True)

t = torch.tensor([ids], device="cuda")
try:
    out = model.prefill(t)
    print("PREFILL OK", flush=True)
except Exception:
    print("\n===== FULL TRACEBACK =====", flush=True)
    tb = traceback.format_exc()
    print(tb, flush=True)
    # also dig into __cause__
    e = sys.exc_info()[1]
    depth = 0
    while e is not None and depth < 6:
        print(f"\n--- cause level {depth}: {type(e).__name__}: {e}", flush=True)
        e = e.__cause__
        depth += 1

model.close()
