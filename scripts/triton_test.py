import torch
import triton
import triton.language as tl


@triton.jit
def add_k(X, Y, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    y = tl.load(Y + offs, mask=m)
    tl.store(OUT + offs, x + y, mask=m)


if __name__ == "__main__":
    print("triton", triton.__version__, flush=True)
    n = 1024
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    o = torch.empty(n, device="cuda")
    add_k[(triton.cdiv(n, 256),)](x, y, o, n, BLOCK=256)
    torch.cuda.synchronize()
    err = (o - (x + y)).abs().max().item()
    print("TRITON KERNEL OK, max err:", err, flush=True)
