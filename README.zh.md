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

在本次 H100 实验中，`HGMMA.SP.64x8x32.F32` 与 `HGMMA.SP.REGOFFSET.64x8x32.F32` 的 128 位指令编码仅在位 74 处不同，最低有效位编号为 0。在所测描述符和寄存器绑定下，逐一对照 512 个输出分量可见，两种形式使用的 A 索引、B 候选索引和 C 索引均相同，稀疏元数据的索引映射有所不同。在交互报告中切换两种形式时，保持线程编号（**Lane**）和输出分量编号（**Component**）相同即可对照。

| 阶段 | 可以复现的实验 | 主要产物 |
|---|---|---|
| P5 编译普查 | 把 6 份 PTX 分别编译到 5 个目标，核对 ELF 与反汇编 | `census.csv` |
| P6 编码扫描 | 对每条基准指令，固定其余位，遍历低 12 位（位 0–11）的全部 4,096 种取值。另做单比特扫描，每次从原始编码出发只翻转一位，依次测试全部 128 位。 | `bits.csv`、`fields.csv` |
| P7 候选分组 | 按机器字去重，比较操作数、助记符、指令族和编译发射记录 | `families.csv`、`candidates.csv` |
| P8 实卡语义 | 用 5,653 次探测恢复 1,536 个输出分量的输入映射，另用 21 组输入检验 | `routes/`、`hopper_metadata.csv`、`holdouts.csv` |
| P8.5 机器码构造 | 重建 6 个 ELF 模板和 8 个内核，其中 1 个是额外的寄存器绑定 | `kernels.csv`、`kernels/` |

**第一次运行**只需 Python 3.10 以上版本和标准库。

```bash
python -m research replay
```

打开 `build/replay/index.html`，可交互查看跨代编译矩阵、128 位扫描图、候选分组及各输出分量的计算路径。回放时，程序读取存档的编译记录和实卡原始输出，重新推导计算路径。我们对 7 种指令形式各使用 3 组留出输入进行检验。将这 21 次检验的预测值与实卡记录值逐项比较，4,608 个输出分量的失配数为 0。

**从源码重做实验**需要把 CUDA 12.8 的 `ptxas` 和 `nvdisasm` 加到 PATH。两个命令可独立运行。

```bash
python -m research derive
python -m research build
```

`derive` 只需 `ptx/` 和 `research/` 两个目录。`build` 还将新生成的内核与公开编码器、实卡哈希逐一核对，并重新分析随附的实卡数据。全新实测需在每个匹配的 Linux GPU 上运行 `python3 -m research capture --device 0`。详见[分步复现实验与更换数据](docs/PROCESS.md)。

在 7 种公开的 SASS 指令形式中，有 5 种出现在 6 份 PTX 对照程序针对相应架构的编译结果中。另 2 种来自单比特扫描。翻转 H100 基准指令的位 74 得到 `REGOFFSET` 形式，翻转 RTX 6000D 基准指令的位 2 得到 `S2_6` 形式。完整候选清单未公开，仅凭公开样本无法重新统计完整研究库的 2,099 项。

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

在 Python 中使用 `Assembler` 时，将仓库根目录加入模块搜索路径，并将 `examples.json`、`blackwell_check.json` 和 `templates/` 目录放在 `tensor_asm.py` 所在的目录中。单独运行 `gpu_check.py --offline` 时还会读取 `gpu_results.json`。以下示例返回 16 字节指令字、完整 cubin 及其接口信息。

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
- `--json` 将元数据打印到标准输出。使用 `-o <name>.cubin` 生成探测内核时，工具会将整份 cubin 的 SHA-256 与存档摘要比对。`hardware_match` 为 `default` 表示匹配默认内核，为 `blackwell_check` 表示匹配额外的 Blackwell 寄存器绑定，为 `null` 表示两者均未匹配。只生成指令字时，工具跳过整内核比对，此时也返回 `null`。
- H100 示例使用固定的共享内存描述符与寄存器绑定。其余架构允许在示例支持的范围内改变寄存器。对新绑定的数值正确性需单独验证。

### 内核接口

`templates/` 中的 6 个 ELF 模板均为目标位置留出 16 个零字节。编码器写入新构造的机器字。Ampere 的两个示例共用一个模板，Hopper 的两个示例也共用一个模板。Blackwell 的默认绑定和自定义绑定各使用一个模板。

生成的探测内核以 `tensor_probe(dst, src)` 为入口，参数为两个独立的 64 位设备指针。启动一个线程块，动态共享内存设为 0。缓冲区按物理片段组织。只有生成 cubin 时，命令行工具输出的 JSON 才包含 `abi.threads`、`abi.src_bytes` 和 `abi.dst_bytes`。例如，运行 `python tensor_asm.py -a sm90a --metadata regoffset -o hopper.cubin --json` 即可查看这些字段。

| 模板后缀 | 输入与输出布局 |
|---|---|
| `-frame` | 32 个线程，每线程 512 字节。线程 t 的寄存器 Rr 在输入和输出中的字节偏移均为 `512*t + 4*(r-8)`，范围 R8 至 R135 |
| `sm90a-probe` | 128 个线程。前 2,048 字节为 A，接着 512 字节为 B，随后每线程 16 字节 C 和 4 字节元数据。每线程输出 16 字节 |
| `sm120a-probe` | 32 个线程。每线程输入 80 字节，A、B、C、两个尺度字分别从偏移 0、16、32、68、72 开始。每线程输出 16 字节 |

## 研究方法与测试

我们通过编译 PTX 建立基线，扫描候选编码，核对反汇编结果，并在真实 GPU 上测量受控输入对应的输出。按目标架构与完整指令助记符的组合去重后，完整研究库共计 2,099 项。同一助记符出现在两个架构上时计为两项。公开实验覆盖其中 7 种指令形式，结论仅适用于所测设备、工具链、操作数绑定和输入。

```bash
python -m unittest -v
```

测试覆盖公开指令目录、指令选择、字节序、寄存器更改、ELF 解析、解码失败后的地址对应、文件损坏与留出检验。我们使用 CUDA 12.8 工具（`ptxas` 12.8.61 和 `nvdisasm` 12.8.55）核对了 7 种公开的 SASS 指令形式。两项工具的版本均与存档一致时，重建测试会在仅含 `ptx/` 和 `research/` 的干净目录中重建 8 个探测内核。若 PATH 中有兼容的 `nvdisasm`，测试还会检查原始指令字及 cubin 中目标 PC 处的指令。单次生成时可加 `--verify` 进行核对。独立 CUDA 示例 `kernels/cuda/mma.cu` 的编译条件见上文的 CUDA 对照验证一节。

这是独立研究项目，与 NVIDIA 无官方隶属关系。
