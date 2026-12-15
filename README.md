# Qwen4-35B-A3B (LookAtMyQuant) on Windows

在 Windows 上跑通 **Qwen4-35B-A3B** 的 LookAtMyQuant 量化版（LAMQ），含全套兼容补丁和实测数据。

> **TL;DR** — LAMQ 官方只支持 Linux + CUDA / Apple Silicon。本仓库提供 Windows 兼容层（`wincompat.py`），
> 实测在 **RTX 4060 Laptop 8GB 显存** 上跑通了 11.8GB 和 5.3GB split 两个版本。

## 实测结果（RTX 4060 Laptop 8GB + 16GB 内存）

| 版本 | 显存 | 加载 | 首 token | 解码速度 | 精度 |
|---|---|---|---|---|---|
| **11.8GB whole pack** | 11.15 GB（溢出 3.15GB） | 27.6 s | 33~44 s | **3.96 tok/s** | 83.50% |
| 5.3GB split | 4.34 GB | 8.2~9.2 s | 4.4~9.1 s | 1.15~1.29 tok/s | 85.07% |
| 原版 BF16（参考） | 69 GB | — | — | — | 85.28% |

**结论**：8GB 显存机器上 11.8GB 版更快（SSD 流式读冷专家的代价 > WDDM 显存溢出）。
详细数据见 [docs/对比测试报告.md](docs/对比测试报告.md)。

## 这是什么模型

**Qwen4-35B-A3B** 是阿里通义千问 2026 年 12 月 4 日发布的开源多模态 MoE 模型：

- 35B 总参数，约 3.8B 激活
- 100 万 token 原生上下文
- 原生支持文本 / 图像 / 视频输入
- Apache-2.0 许可
- 官方：[Hugging Face](https://huggingface.co/Qwen/Qwen4-35B-A3B) | [GitHub](https://github.com/QwenLM/Qwen4)

本仓库用的是第三方 **LookAtMyQuant (LAMQ)** 量化版（11.8GB / 5.3GB split / 3.5GB split 等档位），
相比传统 GGUF 量化能更好保住 Qwen4 的 40.96GB n-gram 事实表。

> 注意：网上有些地方把 "Qwen4-35B" 误写成 "Qwen 435B"，实际没有 435B 这个型号。

## 快速开始

### 1. 环境

```powershell
# Python 3.10 + CUDA torch 2.7.x
conda create -n qlora_env python=3.10
conda activate qlora_env
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118

# LAMQ 运行时（从 GitHub 或 zip 解压后本地安装）
pip install --no-deps --no-build-isolation <lookatmyquant-source-dir>

# Windows 需要 triton-windows（匹配 torch 2.7.1）
pip install triton-windows==3.3.1.post21
```

### 2. 下载模型

从 ModelScope 下载（HF 直连在国内可能很慢）：

```powershell
# 11.8GB whole pack（推荐，速度更快）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\download_lamq.ps1 -Threads 8

# 5.3GB split（省显存，速度较慢）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\download_53.ps1 -Threads 8
```

模型源：[shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB)

### 3. 跑起来

```python
import sys
sys.path.insert(0, r"<repo>/scripts")
import wincompat  # ★ 必须先 import，它修了 8 个 Windows 兼容坑

from runtime_cuda.qwen4.model import load_qwen4_cuda, stream_qwen4_cuda

m, tok = load_qwen4_cuda(r"<models>/Qwen4-35B-A3B-LAMQ-11.8GB", device="cuda")
ids = tok(tok.apply_chat_template(
    [{"role": "user", "content": "你好"}], tokenize=False, add_generation_prompt=True
))["input_ids"]

for p in stream_qwen4_cuda(m, ids, max_tokens=128, temp=0.7, top_p=0.95, top_k=20):
    print(tok.decode(list(p) if isinstance(p, (list, tuple)) else [p]), end="", flush=True)
m.close()
```

模型目录用环境变量指定：`set QWEN4_MODELS_DIR=D:\models`

## 项目结构

```
qwen4-lamq-windows/
├── scripts/
│   ├── wincompat.py            ★ Windows 兼容层（核心，必须先 import）
│   ├── bench.py                速度基准（三种 KV 模式对比）
│   ├── compare_tiers.py        11.8GB vs 5.3GB 对比测试
│   ├── test_53_tuning.py       5.3GB block 配置调优
│   ├── test_53_sweep.py        5.3GB 系统扫描（block × router）
│   ├── download_lamq.ps1       11.8GB 下载脚本（8 线程断点续传）
│   ├── download_53.ps1         5.3GB 下载脚本（复用已下文件）
│   ├── finalize2.ps1           下载后整理校验
│   ├── launch.ps1              启动服务
│   └── test_*.py               诊断测试脚本
├── docs/
│   ├── 跑通报告.md              11.8GB 版完整报告（含 8 个坑的修法）
│   ├── 对比测试报告.md          两版对比数据
│   ├── 下载完成-说明.md         模型下载说明
│   └── 下载进度-明天继续.md     断点续传备忘
├── patches/
│   └── triton_kernels_patch.md 5.3GB 版需要的 kernel 补丁说明
└── README.md
```

## Windows 兼容层修了什么

`scripts/wincompat.py` 解决了 8 个坑（详细说明见 [docs/跑通报告.md](docs/跑通报告.md)）：

| # | 问题 | 修法 |
|---|---|---|
| 1 | `os.pread` 在 Windows 不存在 | 包装 `os.open` 追踪 fd→路径，每次读取用独立句柄（句柄池） |
| 2 | **`os.dup` 在 Windows 共享文件偏移** | 改用独立 `os.open`（dup 反而更糟） |
| 3 | 缺 triton | 装 `triton-windows` |
| 4 | `triton.constexpr_function` 在 3.3 被移除 | 兼容装饰器（自动解包 constexpr） |
| 5 | `constexpr` 不支持 `[]` 索引 | 补 `__getitem__` / `__len__`（**不能加 `__iter__`**） |
| 6 | `memory_clock_rate` 属性缺失 | 替换 `tuning.gpu_info` |
| 7 | triton AST 分析器嵌套元组 bug | 扁平化 `set()` 前的 list |
| 8 | `visit_Starred` / `assignTarget` 不支持嵌套 | 打补丁支持 `*HEADS` 展开和递归解包 |

**顺序很重要**：`import wincompat` 必须在 `import runtime_cuda` 之前。

### 5.3GB split 版额外需要的补丁

5.3GB split 版还要改 `runtime_cuda/inkling/triton_kernels.py` 的一行（triton 3.3 不支持链式布尔），
详见 [patches/triton_kernels_patch.md](patches/triton_kernels_patch.md)。

## 已知限制

- **5.3GB split 版需要调 block 大小**：默认 tuning 按 L4（58 SM）配置 `BLOCK_M=128, BLOCK_N=64`，
  在 4060 上共享内存超限 1KB。用 `tuning.set_override()` 调成 `BLOCK_M=128, BLOCK_N=32` 即可。
- **速度受 PCIe 限制**：8GB 显存跑 11.85GB 模型，溢出的 3.85GB 每 token 要经 PCIe 搬运。
  本机 PCIe 2.0 x8（约 4 GB/s）时约 4 tok/s；如果是 PCIe 4.0 x16（32 GB/s）会快很多。
- **首次运行慢**：triton kernel 编译要 1~2 分钟，之后有缓存。
- **上下文别开太大**：8GB 显存下 KV cache 会自动降到 `host_q8`（走内存）。

## 许可

脚本和文档：MIT。模型权重归 Qwen Team / LookAtMyQuant 作者所有，遵循各自许可。
