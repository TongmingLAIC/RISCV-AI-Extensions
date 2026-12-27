# RISCV-AI-Extensions

[![许可证 · 仅限学术研究](docs/license.zh.svg)](LICENSE)

本项目以五代 NVIDIA GPU 产品的 Tensor Core 指令特征库为基础，研究 **RISC-V 社区 AI 指令扩展的设计方法与指令原语**。项目旨在推动国内 AI 指令扩展相关行业标准和国家标准的完善，并为相关国际标准的制定与修订提供实验依据。

> **本项目仅用于学术研究。**
>
> [学术研究许可证（英文）](LICENSE) 允许开展非商业学术研究和实验复现。使用时须保留原有署名和版权声明，发表成果时须引用本项目。商业使用须事先取得相关权利人的书面许可。

[English](README.md) · [逆向实验手册](docs/PROCESS.md) · [实验结果](docs/RESULTS.md) · [PTX 源码](ptx/) · [逆向代码](research/) · [指令生成](tensor_asm.py)

本仓库展示如何从 PTX 源码、SASS 机器指令和实卡输出中提取并验证指令特征。以矩阵乘加为例，我们比较不同架构如何处理输入精度、稀疏元数据和缩放因子。RISC-V 社区可以据此讨论哪些行为应写入指令规范，哪些细节可由硬件实现自行决定。

> **公开范围**
>
> 我们已建立并持有本项目研究范围内的**全套指令库**，共 **2,099** 个“目标架构＋完整助记符”组合，覆盖 Volta、Turing、Ampere、Hopper 和 Blackwell。本仓库仅公开 **7 个代表性示例**及其生成与验证代码。如需完整指令表、全量编码规则和实验档案请联系我们。

## 从源码到实卡的逆向过程

以 H100 为例，两种稀疏运算只差第 74 位。这个差异会改变乘数的位置，还是改变稀疏选择器的来源？通过 512 个输出分量的逐项配对，实验发现 A、B、C 的对应关系保持一致，变化来自元数据索引。可在交互报告中选择同一个线程和分量，切换两种指令直接比较。

| 阶段 | 可以复现的实验 | 主要产物 |
|---|---|---|
| P5 编译普查 | 把 6 份 PTX 分别编译到 5 个目标，核对 ELF 与反汇编 | `census.csv` |
| P6 编码扫描 | 每个基准遍历 4,096 个低 12 位取值，再逐位翻转 128 位 | `bits.csv`、`fields.csv` |
| P7 候选分组 | 按机器字去重，比较操作数、助记符、指令族和编译发射记录 | `families.csv`、`candidates.csv` |
| P8 实卡语义 | 用 5,653 次探测恢复 1,536 个输出分量的输入映射，另用 21 组输入检验 | `routes/`、`hopper_metadata.csv`、`holdouts.csv` |
| P8.5 机器码构造 | 重建 6 个 ELF 模板和 8 个内核，其中 1 个是额外的寄存器绑定 | `kernels.csv`、`kernels/` |

**第一次运行**只需 Python 3.10 以上版本和标准库。

```bash
python -m research replay
```

打开 `build/replay/index.html`，可交互查看跨代编译矩阵、128 位扫描图、候选分组及任意输出分量的计算路径。此命令读取仓库的编译记录和五代实卡原始输出，重新推导并检查 4,608 个留出分量。基准结果为零误差。

**从源码重做实验**需要把 CUDA 12.8 的 `ptxas` 和 `nvdisasm` 加到 PATH。两个命令可独立运行。

```bash
python -m research derive
python -m research build
```

`derive` 只需 `ptx/` 和 `research/` 两个目录。`build` 还将新生成的内核与公开编码器、实卡哈希逐一核对，并重新分析随附的实卡数据。全新实测需在每个匹配的 Linux GPU 上运行 `python3 -m research capture --device 0`。详见[分步复现实验与更换数据](docs/PROCESS.md)。

本公开实验贯通全部阶段，范围限定在上述示例。它无法重新统计私有库的 2,099 项，也不包含全量候选清单。

## 快速生成指令

需要 Python 3.10 或更高版本。普通生成和离线实验仅使用标准库，在无 GPU、无 CUDA 的机器上也能运行。

```bash
python tensor_asm.py --list
python tensor_asm.py --arch sm120a --input q2.6
python tensor_asm.py --arch sm86 --shape 16x8x16 --input fp16 --acc fp32 --dense -o dense.cubin
python demo.py
python gpu_check.py --offline
```

第二条命令会选择 RTX 6000D 示例。下面两行分别给出机器字的数值和文件中的小端字节序。

```text
128-bit 0x004fde0000003e087110000e0404747e
LE      7e7404040e001071083e000000de4f00
```

## 七个示例

| GPU | 目标 | 公开指令 | 可以观察什么 |
|---|---|---|---|
| Tesla V100S | `sm70` | `HMMA.884.F32.F32.STEP0` | 早期分步运算的第一步 |
| RTX 2080 Ti | `sm75` | `IMMA.8816.S8.S8` | 两组有符号 8 位输入与 32 位整数累加 |
| RTX 3090 | `sm86` | `HMMA.16816.F32` | FP16 输入与 FP32 累加 |
| RTX 3090 | `sm86` | `HMMA.SP.16816.F32` | 同形状下加入稀疏元数据 |
| H100 | `sm90a` | `HGMMA.SP.64x8x32.F32` | 128 线程组的稀疏运算 |
| H100 | `sm90a` | `HGMMA.SP.REGOFFSET.64x8x32.F32` | 改变元数据布局的单比特差异 |
| RTX 6000D | `sm120a` | `MXQMMA.SF.16832.F32.S2_6.S2_6.E8` | 带尺度的 Q2.6 输入与 FP32 累加 |

## 用 CUDA 对照验证稠密矩阵乘加

[kernels/cuda/mma.cu](kernels/cuda/mma.cu) 使用与 [ampere_dense.ptx](ptx/ampere_dense.ptx) 相同的 `mma.sync` 指令变体。一个线程束计算 `D = A × B + C`。输入 A（16 × 16）和 B（16 × 8）为 FP16，累加矩阵 C 和输出 D（均为 16 × 8）为 FP32。每个线程按指令要求打包输入并写回 4 个结果，CPU 按矩阵下标独立计算并逐一核对全部 128 个输出。

需要计算能力 8.0 及以上的 GPU，以及与显卡和主机编译器兼容的 CUDA 工具包。在能让 `nvcc` 检测到显卡的环境中，从仓库根目录运行以下命令。

```bash
nvcc -std=c++17 -O2 -arch=native kernels/cuda/mma.cu -o mma_check
./mma_check
```

Windows 用户可在 Visual Studio x64 开发者终端中将输出文件名改为 `mma_check.exe`，然后运行 `.\mma_check.exe`。`unit` 和 `signed` 沿用 [gpu_check.py](gpu_check.py) 的稠密样例输入，每个位置的预期值分别为 19 和 −34。`layout` 按位置改变 A、B、C 的值，用于发现下标映射错误。三组输入均可用二进制精确表示，计算结果可以逐项精确比较。通过时每组显示 `128/128 outputs match`，结果不符或 CUDA 调用出错时程序返回非零退出码。

要离线检查 Ampere 目标，可将同一份源码编译为 `sm_86` 的机器码，在反汇编结果中查找 `HMMA.16816.F32`。具体寄存器编号由编译器分配。

```bash
nvcc -std=c++17 -O2 -arch=sm_86 -cubin kernels/cuda/mma.cu -o mma_sm86.cubin
nvdisasm -c mma_sm86.cubin
```

## 在真实 GPU 上复现

在装有匹配 GPU、可用 NVIDIA 驱动和 Python 3.10 以上版本的 Linux 主机上运行下列命令。脚本通过标准库 ctypes 调用 `libcuda.so.1`，不依赖 NumPy、PyTorch、私有数据或服务器配置。

```bash
python3 gpu_check.py --device 0
```

设备号是 CUDA 可见设备的序号。脚本检测计算能力，在本机生成匹配的 cubin，确认其 SHA-256，加载内核并读回整个输出缓冲区，按字节比较 CPU 参考值。每次仅启动一个线程块。可加 `--json` 导出详细结果。无匹配架构、驱动报错或输出不符时退出码非零。

每台设备只运行对应示例。复现下表全部结果需要在五个匹配目标上分别运行。表中列出本次实测设备和所用的 CUDA 驱动 API 版本。

| 实测 GPU | 计算能力 | 驱动 API | 指令形式 | 内核执行次数 | 核对的算术分量 |
|---|---|---|---:|---:|---:|
| Tesla V100S | 7.0 | 12.2 | 1 | 2 | 128 |
| RTX 2080 Ti | 7.5 | 13.2 | 1 | 2 | 128 |
| RTX 3090 | 8.6 | 13.2 | 2 | 4 | 512 |
| H100 80GB HBM3 | 9.0 | 13.0 | 2 | 6 | 3,072 |
| RTX 6000D | 12.0 | 13.2 | 1 | 3 | 384 |
| 合计 | | | 7 | 17 | 4,224 |

每项运行单位输入和带负数的输入。H100 两种形式还各跑一组完全相同的非均匀输入。标准布局的 512 个结果均为 19，REGOFFSET 布局的 512 个结果均为 11。RTX 6000D 还运行一次自定义寄存器样例。17 次比对全部通过。设备信息、输入、输出及内核的哈希见 [gpu_results.json](gpu_results.json)。

`python gpu_check.py --offline` 重新生成内核、输入及参考输出，比对存档哈希。GitHub Actions 只运行离线检查。上表的 17 次全缓冲区检查与 P8 的映射探测、留出检验分开统计。对其他显卡、驱动、寄存器组合或输入的适用性需要分别验证。

## 两个可复核的结果

**Hopper 的第 74 位。** 运行 `python demo.py` 会生成两份 H100 cubin 并逐字节比较。它们只有一个字节不同，异或结果为 `0x04`。该字节在目标指令内的偏移为 9，因此差异位是 `9 × 8 + 2 = 74`。位号从小端机器字最低位的 0 开始。这个实验复核编码差异。团队在 H100 上另用非均匀输入观察到了两种元数据布局对结果的影响。

**Blackwell 的数值样例。** 同一脚本还会重建一次 RTX 6000D 实验的自定义内核、输入和预期输出。A、B 的 Q2.6 编码均为 `0x40`，实际值均为 1，尺度字节为 127，累加初值为 3。32 项乘积相加后，每个结果应为 `32 × 1 × 1 + 3 = 35`。脚本将整个缓冲区的 SHA-256 与[实卡记录](blackwell_check.json)比对，覆盖 128 个 FP32 结果和其余寄存器。脚本只做离线比对。

## 使用方式

在自己的 Python 程序中，可将公开版根目录加到模块搜索路径，保留两个 JSON 文件和模板目录的相对位置。以下示例返回 16 字节机器字、完整 cubin 及其接口信息。

```python
from tensor_asm import Assembler

asm = Assembler()
row = asm.select("sm86", shape="16x8x16", input="fp16", acc="fp32", sparse=False)
word, _ = asm.generate(row["arch"], row["name"])
kernel, info = asm.generate(row["arch"], row["name"], cubin=True)
assert kernel[info["offset"]:info["offset"] + 16] == word
print(info["abi"])
```

```bash
# 列出两种 H100 元数据布局，再生成其中一种
python tensor_asm.py -a sm90a --sparse --list
python tensor_asm.py -a sm90a --metadata regoffset -o hopper.bin

# 直接写 SASS，或给按条件选择的指令指定寄存器
python tensor_asm.py -a sm86 -i "HMMA.16816.F32 R8, R12, R16, R20" -o ampere.cubin
python tensor_asm.py -a sm120a --input q2.6 --operands "R8,R12,R16,R20,R24,R28,URZ" -o scaled.cubin --json
```

- 条件只在公开的 7 项中匹配。没有匹配或匹配多项时停止写出。用 `--list` 检查候选。`--shape` 表示指令形状，应用中的大矩阵还需另行分块。
- `.bin` 保存 16 个原始字节，`.hex` 保存十六进制整数，`.json` 保存机器字说明，`.cubin` 保存单个实验内核。工具保留已有文件。
- `--json` 在标准输出中提供结构化记录。`hardware_match` 按整份 cubin 的 SHA-256 匹配历史实卡记录。`default` 和 `blackwell_check` 分别表示默认内核和附加样例，`null` 表示没有对应的整内核记录。
- H100 示例使用固定的共享内存描述符与寄存器绑定。其余架构允许在示例支持的范围内改变寄存器。对新绑定的数值正确性需单独验证。

### 内核接口

`templates/` 中的 6 个 ELF 模板均为目标位置留出 16 个零字节。编码器写入新构造的机器字。Ampere 的两个示例共用一个模板，Hopper 的两个示例也共用一个模板。Blackwell 的默认绑定和自定义绑定各使用一个模板。

入口为 `tensor_probe(dst, src)`，参数为两个独立的 64 位设备指针。使用一个线程块，动态共享内存为 0。请用 `--json` 获取 `abi.threads`、`abi.src_bytes` 和 `abi.dst_bytes`。缓冲区按物理片段组织。

| 模板后缀 | 输入与输出布局 |
|---|---|
| `-frame` | 32 个线程，每线程 512 字节。线程 t 的寄存器 Rr 在输入和输出中的字节偏移均为 `512*t + 4*(r-8)`，范围 R8 至 R135 |
| `sm90a-probe` | 128 个线程。前 2,048 字节为 A，接着 512 字节为 B，随后每线程 16 字节 C 和 4 字节元数据。每线程输出 16 字节 |
| `sm120a-probe` | 32 个线程。每线程输入 80 字节，A、B、C、两个尺度字分别从偏移 0、16、32、68、72 开始。每线程输出 16 字节 |

## 研究方法与测试

我们通过 PTX 编译普查建立基线，扫描候选机器编码，用反汇编确认指令形式，再通过真实 GPU 上的输入激励和输出读回来检验计算行为。2,099 是该研究范围内的组合数，同名指令在不同架构上分别计数。研究范围受设备、工具链和实验输入限制，尚不能据此推断所有硬件编码或所有数值行为。

```bash
python -m unittest -v
```

测试覆盖公开范围、按条件选择、字节序、寄存器更改、ELF 解析、解码失败后的地址对应、文件损坏与留出检验。匹配存档工具版本时，还会在空目录中仅用 PTX 和逆向代码重建全部内核。若 PATH 中有支持对应目标的 `nvdisasm`，还会逐条检查机器字及 cubin 中目标 PC 的反汇编。也可为单次生成加入 `--verify`。本项目的示例使用 CUDA 12.8 工具核对过。

这是独立研究项目，与 NVIDIA 无官方隶属关系。
