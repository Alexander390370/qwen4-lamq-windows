import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")


path = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB", "ple_ngram.bin")
fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

print("=== os.read 单次读取上限测试 ===")
for n in (50, 141, 1000, 4096, 8192, 32768, 65536, 131072, 1 << 20):
    os.lseek(fd, 0, os.SEEK_SET)
    b = os.read(fd, n)
    print(f"read({n:>8}) -> {len(b):>8} bytes {'OK' if len(b) == n else 'SHORT'}")

os.close(fd)
