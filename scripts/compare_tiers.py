"""Compare the 11.8GB whole-pack tier against the 5.3GB split tier.

Measures: load time, VRAM footprint, first-token latency, decode throughput,
and the actual generated text for the same prompts.

Usage:
    python compare_tiers.py                 # run both
    python compare_tiers.py --tier 53       # only the split tier
    python compare_tiers.py --tier 118      # only the whole pack
"""

import argparse
import os
import sys
import time
import traceback

# Model directory: set QWEN4_MODELS_DIR or place models next to the repo.
_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")
sys.path.insert(0, os.path.dirname(_HERE))  # repo root, so `import wincompat` works
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401  must precede runtime_cuda imports

import torch
from runtime_cuda.qwen4.model import load_qwen4_cuda, stream_qwen4_cuda

TIERS = {
    "118": (os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB"), "11.8GB whole pack"),
    "53": (os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-5.3-17.5GB"), "5.3GB split"),
}

PROMPTS = [
    "用一句话介绍你自己。",
    "1+1等于几？只回答数字。",
    "把这句话翻译成英文：今天天气很好。",
]

MAX_TOKENS = 32


def gen_text(model, tok, prompt, max_tokens=MAX_TOKENS):
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    ids = tok(text)["input_ids"]
    t0 = time.time()
    first_t = None
    pieces = []
    n = 0
    for p in stream_qwen4_cuda(model, ids, max_tokens=max_tokens, temp=0.0, top_p=1.0, top_k=0):
        n += 1
        if first_t is None:
            first_t = time.time() - t0
        if isinstance(p, (list, tuple)):
            pieces.append(tok.decode(list(p)))
        elif isinstance(p, str):
            pieces.append(p)
        else:
            pieces.append(tok.decode([p]))
    el = time.time() - t0
    return {
        "first_token_s": first_t,
        "total_s": el,
        "n_tokens": n,
        "decode_tok_s": (n - 1) / (el - (first_t or 0)) if el > (first_t or 0) and n > 1 else 0.0,
        "text": "".join(pieces),
    }


def run_tier(key):
    path, label = TIERS[key]
    print(f"\n{'#'*70}\n# {label}\n# {path}\n{'#'*70}", flush=True)


    if not os.path.isdir(path):
        print(f"  MODEL NOT FOUND: {path}", flush=True)
        return None

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    try:
        model, tok = load_qwen4_cuda(path, device="cuda")
    except Exception:
        print("  LOAD FAILED:", flush=True)
        traceback.print_exc()
        return None
    load_s = time.time() - t0
    alloc = torch.cuda.memory_allocated(0) / 1024**3
    peak = torch.cuda.max_memory_allocated(0) / 1024**3
    free, total = torch.cuda.mem_get_info(0)

    print(f"  load        : {load_s:.1f} s", flush=True)
    print(f"  VRAM alloc  : {alloc:.2f} GB (peak {peak:.2f} GB)", flush=True)
    print(f"  VRAM free   : {free/1024**3:.2f} / {total/1024**3:.2f} GB", flush=True)

    results = []
    for prompt in PROMPTS:
        print(f"\n  prompt: {prompt}", flush=True)
        try:
            r = gen_text(model, tok, prompt)
            results.append(r)
            print(f"    first token : {r['first_token_s']:.1f} s", flush=True)
            print(f"    total       : {r['total_s']:.1f} s for {r['n_tokens']} tokens", flush=True)
            print(f"    decode      : {r['decode_tok_s']:.2f} tok/s", flush=True)
            print(f"    text        : {r['text']!r}", flush=True)
        except Exception:
            print("    GEN FAILED:", flush=True)
            traceback.print_exc()

    model.close()
    del model
    torch.cuda.empty_cache()

    avg_decode = sum(r["decode_tok_s"] for r in results) / len(results) if results else 0.0
    return {
        "label": label,
        "load_s": load_s,
        "vram_gb": alloc,
        "peak_gb": peak,
        "avg_decode": avg_decode,
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["118", "53", "both"], default="both")
    args = ap.parse_args()

    keys = ["118", "53"] if args.tier == "both" else [args.tier]
    out = {}
    for k in keys:
        out[k] = run_tier(k)

    if len(out) == 2 and all(out.values()):
        a, b = out["118"], out["53"]
        print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
        print(f"{'metric':<20}{'11.8GB pack':>18}{'5.3GB split':>18}")
        print("-" * 56)
        print(f"{'load (s)':<20}{a['load_s']:>18.1f}{b['load_s']:>18.1f}")
        print(f"{'VRAM (GB)':<20}{a['vram_gb']:>18.2f}{b['vram_gb']:>18.2f}")
        print(f"{'peak VRAM (GB)':<20}{a['peak_gb']:>18.2f}{b['peak_gb']:>18.2f}")
        print(f"{'decode (tok/s)':<20}{a['avg_decode']:>18.2f}{b['avg_decode']:>18.2f}")
        if b["avg_decode"] > 0 and a["avg_decode"] > 0:
            print(f"\nsplit tier speedup: {b['avg_decode']/a['avg_decode']:.2f}x")


if __name__ == "__main__":
    main()
