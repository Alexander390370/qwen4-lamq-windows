"""Systematic test of the 5.3GB split tier: block configs and router modes."""


import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")

import time

MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-5.3-17.5GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401

import torch
from runtime_cuda.inkling import tuning
from runtime_cuda.qwen4.model import load_qwen4_cuda, stream_qwen4_cuda

PROMPT = "你好"
MAX_TOKENS = 24


def run(bm, bn, router):
    print(f"\n--- BLOCK_M={bm} BLOCK_N={bn} router={router} ---", flush=True)
    t = tuning.Tuning()
    t.prefill = [bm, bn]
    t.gemv = dict(tuning.DEFAULT_GEMV)
    t.source = "manual"
    tuning.set_override(t)

    torch.cuda.empty_cache()
    try:
        model, tok = load_qwen4_cuda(MODEL, device="cuda", router_mode=router)
    except Exception as e:
        print(f"  LOAD FAIL: {type(e).__name__}: {str(e)[:200]}", flush=True)
        return None

    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True)
    ids = tok(text)["input_ids"]
    t1 = time.time()
    n = 0
    first_t = None
    out = []
    try:
        for p in stream_qwen4_cuda(model, ids, max_tokens=MAX_TOKENS, temp=0.0, top_p=1.0, top_k=0):
            n += 1
            if first_t is None:
                first_t = time.time() - t1
            if isinstance(p, (list, tuple)):
                out.append(tok.decode(list(p)))
            elif isinstance(p, str):
                out.append(p)
            else:
                out.append(tok.decode([p]))
    except Exception as e:
        print(f"  GEN FAIL: {type(e).__name__}: {str(e)[:200]}", flush=True)
        model.close()
        return None
    el = time.time() - t1
    decode = (n - 1) / (el - (first_t or 0)) if el > (first_t or 0) and n > 1 else 0
    print(f"  first {first_t:.1f}s, {n} tok / {el:.1f}s, decode {decode:.2f} tok/s", flush=True)
    print(f"  text: {''.join(out)!r}", flush=True)
    model.close()
    return decode


if __name__ == "__main__":
    results = {}
    for bm, bn in [(128, 32), (128, 64), (64, 64), (64, 32), (32, 32)]:
        r = run(bm, bn, "stock")
        results[(bm, bn, "stock")] = r

    # router modes with the best block config
    best = max(results, key=lambda k: results[k] or 0)
    print(f"\n>>> best block config: BLOCK_M={best[0]} BLOCK_N={best[1]} ({results[best]} tok/s)", flush=True)
    for rm in ["balanced", "fast"]:
        r = run(best[0], best[1], rm)
        results[(best[0], best[1], rm)] = r

    print(f"\n{'='*60}\nRESULTS\n{'='*60}", flush=True)
    for k, v in results.items():
        print(f"  {k}: {v}", flush=True)
