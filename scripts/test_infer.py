import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")

import time
import traceback

MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401  (installs os.pread / triton / tuning shims)

import torch
from runtime_cuda.qwen4.model import load_qwen4_cuda, stream_qwen4_cuda

PROMPT = "用一句话介绍你自己。"
MAX_TOKENS = 48


def main():
    t0 = time.time()
    print("loading...", flush=True)
    model, tok = load_qwen4_cuda(MODEL, device="cuda", router_mode="stock")
    load_s = time.time() - t0
    print(f"loaded in {load_s:.1f}s", flush=True)
    print(f"VRAM allocated {torch.cuda.memory_allocated(0)/1024**3:.2f} GB", flush=True)

    msgs = [{"role": "user", "content": PROMPT}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors=None)["input_ids"]
    print(f"prompt tokens: {len(ids)}", flush=True)
    print(f"--- generating (max {MAX_TOKENS} tokens) ---", flush=True)

    t1 = time.time()
    out = []
    ntok = 0
    try:
        for piece in stream_qwen4_cuda(
            model,
            ids,
            max_tokens=MAX_TOKENS,
            temp=0.0,
            top_p=1.0,
            top_k=0,
        ):
            # piece may be str or token id depending on runtime version
            if isinstance(piece, str):
                out.append(piece)
                print(piece, end="", flush=True)
            else:
                out.append(str(piece))
            ntok += 1
    except Exception:
        traceback.print_exc()
    gen_s = time.time() - t1
    print("\n--- done ---", flush=True)
    print(f"generated ~{ntok} pieces in {gen_s:.1f}s => {ntok/gen_s:.2f} tok/s", flush=True)
    print(f"output text: {''.join(out)!r}", flush=True)

    model.close()
    print("closed", flush=True)


if __name__ == "__main__":
    main()
