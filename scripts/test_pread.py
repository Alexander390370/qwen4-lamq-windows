import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")

import threading

sys.path.insert(0, _HERE)
import wincompat  # noqa: F401

# Now instrument: verify os.pread returns exactly n bytes
path = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB", "ple_ngram.bin")
fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
print("fd:", fd, "size:", os.fstat(fd).st_size)

for n, off in [(50, 0), (50, 12345), (6204, 0), (141, 100000), (7000, 5000000)]:
    b = os.pread(fd, n, off)
    print(f"pread(n={n}, off={off}) -> {len(b)} bytes {'OK' if len(b)==n else 'SHORT!'}")

# Test threaded access (simulating ThreadPoolExecutor)
results = []


def worker(n, off):
    results.append((n, off, len(os.pread(fd, n, off))))


threads = [threading.Thread(target=worker, args=(50, i * 100)) for i in range(32)]
for t in threads:
    t.start()
for t in threads:
    t.join()
bad = [r for r in results if r[2] != r[0]]
print(f"threaded: {len(results)} reads, {len(bad)} short")
if bad:
    print("bad examples:", bad[:5])

os.close(fd)
