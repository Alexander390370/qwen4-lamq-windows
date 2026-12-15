"""Benchmark generation speed with different settings."""

import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")
MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401

import torch
from runtime_cuda.qwen4.model import load_qwen4_cuda, stream_qwen4_cuda

PROMPT = "你好"
MAX_TOKENS = 24


def run(label, **kwargs):
    print(f"\n{'='*60}\n{label}\n{'='*60}", flush=True)
    torch.cuda.empty_cache()
    t0 = time.time()
    try:
        model, tok = load_qwen4_cuda(MODEL, device="cuda", **kwargs)
    except Exception as e:
        print(f"  LOAD FAILED: {type(e).__name__}: {e}", flush=True)
        return
    load_s = time.time() - t0
    alloc = torch.cuda.memory_allocated(0) / 1024**3
    print(f"  load {load_s:.1f}s, VRAM alloc {alloc:.2f} GB", flush=True)

    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True)
    ids = tok(text)["input_ids"]

    # warmup / first-token (includes kernel compile)
    t1 = time.time()
    n = 0
    first_t = None
    out = []
    try:
        for piece in stream_qwen4_cuda(model, ids, max_tokens=MAX_TOKENS, temp=0.0, top_p=1.0, top_k=0):
            n += 1
            if first_t is None:
                first_t = time.time() - t1
            # stream_qwen4_cuda yields token-id lists
            if isinstance(piece, (list, tuple)):
                out.append(tok.decode(list(piece)))
            elif isinstance(piece, str):
                out.append(piece)
            else:
                out.append(tok.decode([piece]))
    except Exception as e:
        print(f"  GEN FAILED: {type(e).__name__}: {e}", flush=True)
        model.close()
        return
    el = time.time() - t1
    decode_t = el - (first_t or 0)
    decode_n = max(1, n - 1)
    print(f"  first token {first_t:.1f}s (includes kernel compile)", flush=True)
    print(f"  {n} tokens total in {el:.1f}s", flush=True)
    print(f"  decode speed: {decode_n/decode_t:.2f} tok/s (excl. first token)", flush=True)
    print(f"  text: {''.join(out)!r}", flush=True)
    model.close()


if __name__ == "__main__":
    run("A: default (kv auto)")
    run("B: kv_mode=q4_0 (smallest KV)", kv_mode="q4_0")
    run("C: kv_mode=bf16 (best quality)", kv_mode="bf16")
