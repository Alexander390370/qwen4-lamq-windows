# 5.3GB split 版需要的 kernel 补丁

5.3GB split 版在 Windows + triton 3.3 上跑会遇到两个额外问题，都需要改
`runtime_cuda/inkling/triton_kernels.py`。

## 问题 1：triton 3.3 不支持链式布尔运算符

**报错**：
```
triton.compiler.errors.UnsupportedLanguageConstruct: at 78:15:
chained boolean operators (A or B or C) are not supported; use parentheses to split the chain.
```

**位置**：`runtime_cuda/inkling/triton_kernels.py:132`

**原代码**：
```python
if KIND == 1 or KIND == 2 or (KIND == 0 and LUT.dtype.element_ty == tl.float32):
    wl = (w - wh.to(tl.float32)).to(tl.float16)
    acc = tl.dot(xh, tl.trans(wl), acc)
```

**修法**（拆成嵌套 if）：
```python
_wl_needed = False
if KIND == 1:
    _wl_needed = True
elif KIND == 2:
    _wl_needed = True
elif KIND == 0 and LUT.dtype.element_ty == tl.float32:
    _wl_needed = True
if _wl_needed:
    wl = (w - wh.to(tl.float32)).to(tl.float16)
    acc = tl.dot(xh, tl.trans(wl), acc)
```

注意：`runtime_cuda` 装在 site-packages 里，**改的是
`<env>/lib/site-packages/runtime_cuda/inkling/triton_kernels.py`**，不是源码目录。

## 问题 2：共享内存超限 1 KB

**报错**：
```
triton.runtime.errors.OutOfResources: out of resource: shared memory,
Required: 102400, Hardware limit: 101376. Reducing block sizes or `num_stages` may help.
```

**原因**：默认 tuning 会找最接近的已测显卡。RTX 4060 Laptop（24 SM）匹配到的是
NVIDIA L4（58 SM），prefill 配置为 `BLOCK_M=128, BLOCK_N=64`，需要 102400 字节共享内存，
而 4060 的上限是 101376。

**修法**：用 `tuning.set_override()` 调小 block。在加载模型前：

```python
from runtime_cuda.inkling import tuning

t = tuning.Tuning()
t.prefill = [128, 32]        # 或 [32, 32]，实测速度差别不大
t.gemv = dict(tuning.DEFAULT_GEMV)
t.source = "manual"
tuning.set_override(t)
```

## 各 block 配置实测（router=stock，RTX 4060 Laptop）

| BLOCK_M | BLOCK_N | 结果 |
|---|---|---|
| 128 | 64 | ❌ 共享内存超限 |
| 128 | 32 | ✅ 1.15 tok/s |
| 64 | 64 | ✅ 1.21 tok/s |
| 64 | 32 | ✅ 1.19 tok/s |
| 32 | 32 | ✅ 1.23 tok/s |

## router 模式（BLOCK_M=32, BLOCK_N=32）

| router | 速度 |
|---|---|
| stock | 1.23 tok/s |
| balanced | 1.18 tok/s |
| fast | 1.29 tok/s |
