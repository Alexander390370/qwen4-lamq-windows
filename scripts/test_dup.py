import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")


path = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB", "ple_ngram.bin")
fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

print("=== 测试 os.dup 是否共享偏移 ===")
d1 = os.dup(fd)
d2 = os.dup(fd)
os.lseek(fd, 100, os.SEEK_SET)
print("after seek fd->100:")
print("  fd pos:", os.lseek(fd, 0, os.SEEK_CUR))
print("  d1 pos:", os.lseek(d1, 0, os.SEEK_CUR))
print("  d2 pos:", os.lseek(d2, 0, os.SEEK_CUR))

os.lseek(d1, 5000, os.SEEK_SET)
print("after seek d1->5000:")
print("  fd pos:", os.lseek(fd, 0, os.SEEK_CUR))
print("  d1 pos:", os.lseek(d1, 0, os.SEEK_CUR))

print("\n=== 测试 dup 后并发读 ===")
import threading

results = []
lock = threading.Lock()


def worker(i):
    # each worker uses its OWN dup
    d = os.dup(fd)
    off = i * 1000
    os.lseek(d, off, os.SEEK_SET)
    b = os.read(d, 50)
    os.close(d)
    with lock:
        results.append((off, len(b)))


ts = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
for t in ts:
    t.start()
for t in ts:
    t.join()
bad = [r for r in results if r[1] != 50]
print(f"{len(results)} reads, {len(bad)} short")
if bad:
    print("bad:", bad[:5])

os.close(fd)
os.close(d1)
os.close(d2)
