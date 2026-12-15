import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")

import traceback

MODEL = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB")
sys.path.insert(0, _HERE)

import wincompat  # noqa: F401

import pathlib

import numpy as np

import os as _os
from runtime_cuda.qwen4 import codec
from runtime_cuda.qwen4.codec import PLETableReader
from runtime_cuda.qwen4.model import st_load_pt

mdir = pathlib.Path(MODEL)
luts_np = {k: v.cpu().numpy() for k, v in st_load_pt(str(mdir / "luts.safetensors")).items()}

r = PLETableReader(mdir, luts_np, 0.0, io_workers=1)
print("dim:", r.dim, "num_rows:", r.num_rows, "buckets:", len(r.buckets))

# instrument _pread_one
orig = r._pread_one
calls = []


def traced(req):
    rb, off = req
    out = orig(req)
    calls.append((rb, off, len(out)))
    return out


r._pread_one = traced

# monkeypatch os.pread to also trace
orig_pread = _os.pread


def traced_pread(fd, n, off):
    b = orig_pread(fd, n, off)
    if len(b) != n:
        print(f"  !! SHORT pread: asked {n}, got {len(b)} at off {off}", flush=True)
    return b


_os.pread = traced_pread
codec.os.pread = traced_pread

rng = np.random.default_rng(0)
ids = rng.integers(0, min(r.num_rows, 10_000_000), size=(1, 20), dtype=np.int64)
print("ids:", ids[0][:8], "...")

try:
    out = r.lookup_rows(ids)
    print("OK", out.shape)
except Exception:
    traceback.print_exc()

print(f"\n_pread_one calls: {len(calls)}")
for c in calls[:10]:
    print("  rb=%d off=%d -> got %d %s" % (c[0], c[1], c[2], "OK" if c[0] == c[2] else "SHORT"))

r.close()
