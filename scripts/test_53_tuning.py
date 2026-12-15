"""Test the 5.3GB split tier with a smaller prefill block config.

The default tuning picks the nearest measured card (NVIDIA L4, 58 SMs) which
sets prefill BLOCK_M=128, BLOCK_N=64. On this RTX 4060 Laptop (24 SMs) the
_packed_mm_kernel then needs 102400 bytes of shared memory, just over the
101376-byte hardware limit. Try smaller blocks.
"""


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


def try_config(bm, bn, gw, mm, mt, at):
    print(f"\n{'='*60}\nBLOCK_M={bm} BLOCK_N={bn}\n{'='*60}", flush=True)
    t = tuning.Tuning()
    t.prefill = [bm, bn]
    t.gemv = dict(tuning.DEFAULT_GEMV)
    t.source = "manual"
    tuning.set_override(t)

    torch.cuda.empty_cache()
    t0 = time.time()
    try:
        model, tok = load_qwen4_cuda(MODEL, device="cuda")
    except Exception as e:
        print(f"  LOAD FAILED: {type(e).__name__}: {e}", flush=True)
        return None
    print(f"  load {time.time()-t0:.1f}s, VRAM {torch.cuda.memory_allocated(0)/1024**3:.2f} GB", flush=True)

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
        print(f"  GEN FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
        model.close()
        return None
    el = time.time() - t1
    decode = (n - 1) / (el - (first_t or 0)) if el > (first_t or 0) and n > 1 else 0
    print(f"  first token {first_t:.1f}s, {n} tok in {el:.1f}s, decode {decode:.2f} tok/s", flush=True)
    print(f"  text: {''.join(out)!r}", flush=True)
    model.close()
    return decode


if __name__ == "__main__":
    for bm, bn in [(64, 32), (64, 64), (32, 32), (128, 32)]:
        r = try_config(bm, bn, None, None, None, None)
        if r and r > 0:
            print(f"\n>>> SUCCESS with BLOCK_M={bm}, BLOCK_N={bn}, decode={r:.2f} tok/s", flush=True)
            break
