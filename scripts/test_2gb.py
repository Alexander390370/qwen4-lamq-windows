import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("QWEN4_MODELS_DIR") or os.path.join(os.path.dirname(_HERE), "models")


path = os.path.join(MODELS, "Qwen4-35B-A3B-LAMQ-11.8GB", "ple_ngram.bin")
size = os.path.getsize(path)
print("file size:", size, "= %.2f GB" % (size / 1024**3))

fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

print("\n=== 关键偏移测试 (2GB 边界) ===")
tests = [
    0,
    1000,
    (1 << 31) - 100,       # just under 2 GiB
    1 << 31,               # 2 GiB exactly
    (1 << 31) + 1000,      # just over 2 GiB
    3 << 30,               # 3 GiB
    2691676980,            # the offset that failed
    2720715280,            # another failing offset
    5 << 30,               # 5 GiB
]
for off in tests:
    if off >= size:
        print(f"off={off:>12} (beyond EOF, skip)")
        continue
    os.lseek(fd, off, os.SEEK_SET)
    got = os.lseek(fd, 0, os.SEEK_CUR)
    b = os.read(fd, 50)
    status = "OK" if len(b) == 50 else "SHORT"
    pos_ok = "seek-OK" if got == off else f"SEEK-WRONG({got})"
    print(f"off={off:>12} seek->{got:>12} read={len(b):>3} {status:>5} {pos_ok}")

os.close(fd)
