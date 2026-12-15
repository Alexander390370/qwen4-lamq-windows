"""Reproduce PLE lookup, testing different io_workers values."""


import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")

import traceback

MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401

import json
import pathlib

import numpy as np

from runtime_cuda.qwen4.codec import PLETableReader
from runtime_cuda.qwen4.model import st_load_pt

mdir = pathlib.Path(MODEL)
luts_raw = st_load_pt(str(mdir / "luts.safetensors"))
luts_np = {k: v.cpu().numpy() for k, v in luts_raw.items()}

rng = np.random.default_rng(0)

for workers in (1, 4, 16):
    print(f"\n===== io_workers={workers} =====", flush=True)
    try:
        r = PLETableReader(mdir, luts_np, 0.0, io_workers=workers)
        print("dim:", r.dim, "num_rows:", r.num_rows, flush=True)
        ids = rng.integers(0, min(r.num_rows, 10_000_000), size=(1, 137), dtype=np.int64)
        out = r.lookup_rows(ids)
        print(f"OK shape={out.shape} sample={out.reshape(-1, out.shape[-1])[0][:3]}", flush=True)
        r.close()
    except Exception:
        print("FAILED:", flush=True)
        traceback.print_exc()
