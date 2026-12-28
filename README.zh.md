# RISCV-AI-Extensions

[![许可证 · 仅限学术研究](docs/license.zh.svg)](LICENSE)

[English](README.md) · [逆向实验手册](docs/PROCESS.md) · [实验结果](docs/RESULTS.md) · [PTX 源码](ptx/) · [逆向代码](research/) · [指令生成](tensor_asm.py)

**设计 RISC-V AI 扩展时，矩阵乘加的哪些行为需要写入指令规范，哪些细节可以留给硬件实现？**

同样是计算 `D = A × B + C`，输入精度、稀疏元数据的解释方式和缩放因子的作用位置都可能影响结果。本项目以五代 NVIDIA GPU 的 Tensor Core 指令特征库为基础，对照 PTX 源码、SASS 机器指令和实卡输出，研究 **RISC-V AI 指令扩展的设计方法与指令原语**。

研究成果可为 RISC-V 社区的指令设计讨论提供实验依据，推动国内 AI 指令扩展相关行业标准和国家标准的完善，并为国际标准的制定与修订提供参考。

> **本项目仅用于学术研究。**
>
> [学术研究许可证（英文）](LICENSE) 允许开展非商业学术研究和实验复现。使用时须保留原有署名和版权声明，发表成果时须引用本项目。商业使用须事先取得相关权利人的书面许可。

## H100 指令编码中的位 74 改变了什么？

以 NVIDIA H100 为例，`HGMMA.SP.64x8x32.F32` 与 `HGMMA.SP.REGOFFSET.64x8x32.F32` 的 128 位指令编码仅在位 74 处不同（最低有效位编号为 0）。

在 [H100 对照程序](gpu_check.py)中，每组测试都向两种形式提供相同的输入字节。前两组的输出一致，第三组却出现了差异。表中每个结果都是对应的 512 个输出分量的共同取值，可与[实卡存档摘要](gpu_results.json)核对。

| 输入 | 标准形式 | `REGOFFSET` 形式 |
|---|---:|---:|
| `unit`，各矩阵分别填入固定正值 | 19 | 19 |
| `signed`，包含负值 | −34 | −34 |
| `layout`，B 和元数据随位置变化 | 19 | 11 |

**两种形式的差异在于稀疏元数据的索引映射。** 在所测描述符和寄存器绑定下，对照全部 512 个输出分量可以看到，两种形式使用的 A 索引、B 候选索引和 C 索引均相同。每组 4 个 B 候选元素中，稀疏元数据 `E` 决定哪 2 个参与计算。

在 `unit` 和 `signed` 中，每组 B 候选值都相同，选取不同位置也不会改变乘积之和。在 `layout` 中，每组 B 候选值为 `[1, 1, 0, 0]`。以 `D[0]` 的第三组乘积为例，标准形式从 `E[2]` 读取 `0x4`，选中两个 1。`REGOFFSET` 形式从 `E[16]` 读取 `0xE`，选中两个 0。

这组输入中，A 的元素均为 1，C 的初值均为 3。标准形式的每个输出分量都有 8 组非零乘积，得到 `3 + 8 × 2 = 19`。`REGOFFSET` 形式只有 4 组贡献非零乘积，得到 `3 + 4 × 2 = 11`。

### 离线复核指令编码与计算路径

在仓库根目录运行以下命令。离线复核只需 Python 3.10 或更高版本及其标准库，无需安装 CUDA 或配备 GPU。

```bash
python demo.py
python gpu_check.py --offline
python -m research replay
```

`demo.py` 逐字节比较两份 H100 cubin。唯一的差异出现在指令内偏移为 9 的字节，两者异或为 `0x04`。按小端指令字计算，差异位的编号为 `9 × 8 + 2 = 74`。 `gpu_check.py --offline` 根据表中的输入重建参考输出，与实卡存档中的哈希比对。

`replay` 根据存档的编译记录和实卡原始输出重新推导计算路径。打开 `build/replay/index.html`，将线程编号（**Lane**）和输出分量编号（**Component**）均设为 0，切换两种 H100 指令形式，对照 `D[0]` 下的第三组乘积即可查看元数据索引。报告还包含跨架构编译矩阵、128 位扫描图和候选分组。

## 五代 GPU 上的七种指令形式

对照 RTX 3090 的两种指令形式，可以观察稠密矩阵乘加引入稀疏元数据后的变化。H100 的两种形式进一步展示元数据索引映射的差异。RTX 6000D 示例则展示缩放因子如何参与计算。

| GPU | 目标架构 | SASS 助记符 | 可对照的指令特征 |
|---|---|---|---|
| Tesla V100S | `sm70` | `HMMA.884.F32.F32.STEP0` | 早期分步运算的第一步 |
| RTX 2080 Ti | `sm75` | `IMMA.8816.S8.S8` | 两组有符号 8 位输入与 32 位整数累加 |
| RTX 3090 | `sm86` | `HMMA.16816.F32` | FP16 输入与 FP32 累加 |
| RTX 3090 | `sm86` | `HMMA.SP.16816.F32` | 同形状下加入稀疏元数据 |
| H100 | `sm90a` | `HGMMA.SP.64x8x32.F32` | 128 线程组的稀疏运算 |
| H100 | `sm90a` | `HGMMA.SP.REGOFFSET.64x8x32.F32` | 位 74 的取值区分这两种元数据索引映射 |
| RTX 6000D | `sm120a` | `MXQMMA.SF.16832.F32.S2_6.S2_6.E8` | 带缩放因子的 Q2.6 输入与 FP32 累加 |

> **公开范围**
>
> 完整研究库覆盖 Volta、Turing、Ampere、Hopper 和 Blackwell。按目标架构和完整助记符的组合去重后，共计 **2,099** 项。同一助记符出现在两个架构上时计为两项。仓库公开其中 **7 种代表性指令形式**及其生成和验证代码。仅凭公开样本无法独立统计完整库的规模。如需完整指令表、编码规则和实验档案，请联系我们。

## 从 PTX 源码到实卡输出

**哪些指令形式直接来自编译结果？** 将 6 份 PTX 对照程序分别面向 5 个目标架构编译，30 个组合中有 17 个编译成功。7 种公开 SASS 指令形式中，有 5 种出现在对应架构的入口代码里。其余 2 种来自单比特扫描。翻转 H100 基准指令的位 74 得到 `REGOFFSET` 形式，翻转 RTX 6000D 基准指令的位 2 得到 `S2_6` 形式。

**推导出的输入映射能否预测新输入的结果？** 通过 5,653 次探测，可恢复 1,536 个输出分量各自对应的输入索引。对 7 种指令形式各使用 3 组未参与推导的输入进行检验。将这 21 次留出检验的预测值与实卡记录值逐项比较，**4,608 个输出分量的失配数为 0**。

[公开实验结果](docs/RESULTS.md)仅适用于所测设备、工具链、操作数绑定和输入。编译器拒绝某个源码与目标架构的组合，不能据此判定硬件是否支持相应操作。舍入边界、溢出和 NaN 行为仍需单独检验。

### 如何核对实验依据

离线回放后，可在 `build/replay/` 下查看以下文件。

| 研究问题 | 核对方法 | 文件 |
|---|---|---|
| 编译器为各架构生成了哪些指令？ | 将 ELF 文件中的指令字节与入口代码的反汇编结果比对。 | `census.csv` |
| 哪些编码位会影响解码？ | 对每条基准指令，固定其余位，遍历低 12 位（位 0–11）的全部 4,096 种取值。另做单比特扫描，每次从原始编码出发只翻转一位，依次测试全部 128 位。 | `bits.csv`、`fields.csv` |
| 哪些候选编码属于同一形式？ | 将指令字去重，按助记符和操作数分组，再与编译结果对照。 | `families.csv`、`candidates.csv` |
| 每个输出由哪些输入决定？ | 根据探测结果推导输入索引，再用留出输入检验预测值。 | `routes/`、`hopper_metadata.csv`、`holdouts.csv` |
| 能否重建相同的内核？ | 用 6 个 ELF 模板重建 8 个内核，其中包含 RTX 6000D 的一组额外寄存器绑定，再与实卡记录中的哈希比对。 | `kernels.csv`、`kernels/` |

### 从源码重建内核

将 CUDA 12.8 的 `ptxas` 和 `nvdisasm` 加入 PATH。以下两条命令可以独立运行。

```bash
python -m research derive
python -m research build
```

`derive` 只需 `ptx/` 和 `research/` 两个目录。`build` 还会将重建的内核与公开编码器的输出及存档中的内核哈希比对，再分析已有的实卡数据。如需重新采集数据，可在配有对应 GPU 的 Linux 主机上分别运行 `python3 -m research capture --device 0`。操作步骤与数据格式见[逆向实验手册](docs/PROCESS.md)。

## 实卡输出与 CPU 参考结果的对照

GPU 输出缓冲区的每个字节都与 CPU 参考结果一致吗？7 种指令形式都使用了 `unit` 和 `signed` 两组输入。H100 的两种形式还分别使用了 `layout` 输入，RTX 6000D 另有一组自定义寄存器绑定。**17 次全缓冲区比对全部通过**，共核对 4,224 个算术输出分量。

| 实测 GPU | 计算能力 | 驱动 API | 指令形式 | 内核执行次数 | 核对的算术分量 |
|---|---|---|---:|---:|---:|
| Tesla V100S | 7.0 | 12.2 | 1 | 2 | 128 |
| RTX 2080 Ti | 7.5 | 13.2 | 1 | 2 | 128 |
| RTX 3090 | 8.6 | 13.2 | 2 | 4 | 512 |
| H100 80GB HBM3 | 9.0 | 13.0 | 2 | 6 | 3,072 |
| RTX 6000D | 12.0 | 13.2 | 1 | 3 | 384 |
| 合计 | | | 7 | 17 | 4,224 |

这 17 次内核执行与推导输入映射所用的 5,653 次探测、21 次留出检验分开统计。表中 GPU 型号和驱动 API 版本对应存档中的运行环境。其他设备、驱动、寄存器绑定和输入需另行验证。

`python gpu_check.py --offline` 可核对 [gpu_results.json](gpu_results.json) 中 5 个目标架构的内核、输入和输出哈希。GitHub Actions 只运行离线检查。

### 在匹配的 GPU 上复现

每台设备只运行与其计算能力匹配的示例。复现整张表需在 5 个匹配目标上分别运行以下命令。Linux 主机需安装可用的 NVIDIA 驱动和 Python 3.10 或更高版本。检查程序通过标准库 ctypes 调用 `libcuda.so.1`，不依赖 NumPy、PyTorch、私有数据或服务器配置。

```bash
python3 gpu_check.py --device 0
```

设备号是 CUDA 可见设备的序号。程序检测计算能力，在本机生成匹配的 cubin，核对其 SHA-256，再为每个内核启动一个线程块。程序读回整个输出缓冲区，与 CPU 参考结果逐字节比对。可加 `--json` 导出详细结果。目标架构不匹配、驱动报错或输出不符时，程序返回非零退出码。

## 生成指令并核对 Q2.6 运算

Blackwell 输入片段中的一个字节如何参与 FP32 结果的计算？RTX 6000D 示例使用有符号 Q2.6 输入和独立的缩放字节。以下命令依次列出公开指令形式、显示 RTX 6000D 指令字并生成 Ampere 稠密矩阵乘加内核。只需 Python 3.10 或更高版本及其标准库即可离线运行。

```bash
python tensor_asm.py --list
python tensor_asm.py --arch sm120a --input q2.6
python tensor_asm.py --arch sm86 --shape 16x8x16 --input fp16 --acc fp32 --dense -o dense.cubin
```

第二条命令显示 RTX 6000D 默认寄存器绑定下的指令编码。第一行是 128 位整数，第二行是写入二进制文件时的小端字节序。

```text
128-bit 0x004fde0000003e087110000e0404747e
LE      7e7404040e001071083e000000de4f00
```

对于同一 GPU 上的 **自定义寄存器绑定**，`python demo.py` 可离线重建内核、输入和预期输出。A、B 的输入字节均为 `0x40`，按 Q2.6 解释为 1。缩放字节为 127，对应缩放因子 1。累加初值为 3，因此 128 个 FP32 输出分量的预期值均为 `32 × 1 × 1 + 3 = 35`。

在这组绑定和输入下，重建的内核、输入和预期输出的 SHA-256 均与 [RTX 6000D 实卡记录](blackwell_check.json)一致。比对覆盖完整缓冲区，包括其余寄存器。

## 用 CUDA 核对稠密矩阵乘加的下标映射

当矩阵中各元素的值相同时，即使读错位置，结果也可能相同。怎样检查每个线程访问的矩阵下标是否正确？

[kernels/cuda/mma.cu](kernels/cuda/mma.cu) 使用与 [ampere_dense.ptx](ptx/ampere_dense.ptx) 相同的 `mma.sync` 指令变体。一个线程束计算 `D = A × B + C`。输入 A（16 × 16）和 B（16 × 8）为 FP16，累加矩阵 C 和输出 D（均为 16 × 8）为 FP32。每个线程按指令要求打包输入并写回 4 个结果，CPU 按矩阵下标独立计算并逐一核对全部 128 个输出。

`unit` 和 `signed` 沿用 [gpu_check.py](gpu_check.py) 的稠密示例输入，每个位置的预期值分别为 19 和 −34。稠密示例的 `layout` 输入让 A、B、C 的值随位置变化，以便发现下标映射错误。这 3 组输入及其计算结果均可用二进制精确表示，因此可以逐项判断是否相等。

需要计算能力 8.0 及以上的 GPU，以及与显卡和主机编译器兼容的 CUDA 工具包。在能让 `nvcc` 检测到显卡的环境中，从仓库根目录运行以下命令。

```bash
nvcc -std=c++17 -O2 -arch=native kernels/cuda/mma.cu -o mma_check
./mma_check
```

在 Windows 上，可在 Visual Studio x64 开发者终端中将输出文件名改为 `mma_check.exe`，然后运行 `.\mma_check.exe`。通过时每组显示 `128/128 outputs match`。结果不符或 CUDA 调用出错时，程序返回非零退出码。

要离线检查 Ampere 目标，可将同一份源码编译为 `sm_86` 的机器码，在反汇编结果中查找 `HMMA.16816.F32`。具体寄存器编号由编译器分配。

```bash
nvcc -std=c++17 -O2 -arch=sm_86 -cubin kernels/cuda/mma.cu -o mma_sm86.cubin
nvdisasm -c mma_sm86.cubin
```

## 对 RISC-V AI 指令扩展设计的启示

H100 案例提供了一种检验稀疏指令定义的方法。给定相同的矩阵片段和元数据，不同实现者能否依据规范为每个输出分量选出相同的元素？对照 RTX 6000D 的低精度运算，还可以检查规范是否写清每个输入对应的缩放因子，以及缩放后的乘积如何参与累加。

规范可以明确元素选择规则、数值解释和累加方式，把内部寄存器布局留给具体实现。这里给出的位号与寄存器绑定仅描述所测 NVIDIA 指令，不能直接作为 RISC-V 的编码要求。

## 生成指令字与探测内核

### Python 接口

下面的 Ampere 示例用于检查内核是否包含指定的指令。程序分别生成 16 字节指令字和完整 cubin，再根据返回的偏移量，核对内核中对应位置的字节是否与指令字一致。

要导入 `Assembler`，请将仓库根目录加入 Python 模块搜索路径，并将 `examples.json`、`blackwell_check.json` 和 `templates/` 目录与 `tensor_asm.py` 放在同一目录下。单独运行 `gpu_check.py --offline` 时还会读取 `gpu_results.json`。

```python
from tensor_asm import Assembler

asm = Assembler()
row = asm.select("sm86", shape="16x8x16", input="fp16", acc="fp32", sparse=False)
word, _ = asm.generate(row["arch"], row["name"])
kernel, info = asm.generate(row["arch"], row["name"], cubin=True)
assert kernel[info["offset"]:info["offset"] + 16] == word
print(info["abi"])
```

### 指令选择与寄存器绑定

```bash
# 列出两种 H100 元数据布局，再生成其中一种
python tensor_asm.py -a sm90a --sparse --list
python tensor_asm.py -a sm90a --metadata regoffset -o hopper.bin

# 直接写 SASS，或给按条件选择的指令指定寄存器
python tensor_asm.py -a sm86 -i "HMMA.16816.F32 R8, R12, R16, R20" -o ampere.cubin
python tensor_asm.py -a sm120a --input q2.6 --operands "R8,R12,R16,R20,R24,R28,URZ" -o scaled.cubin --json
```

- 筛选范围限于 7 种公开指令形式。没有匹配项或有多个匹配项时，程序停止生成。可用 `--list` 查看候选项。`--shape` 指定单条指令处理的矩阵块形状，较大的矩阵还需分块。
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
| `sm120a-probe` | 32 个线程。每线程输入 80 字节，A、B、C、两个缩放因子字分别从偏移 0、16、32、68、72 开始。每线程输出 16 字节 |

## 测试范围与工具版本

测试覆盖 7 种公开的 SASS 指令形式，检查指令选择、字节序、寄存器更改、ELF 解析、解码失败后的地址对应、文件损坏处理和留出输入的预测结果。

```bash
python -m unittest -v
```

这 7 种指令形式的验证使用 CUDA 12.8 工具（`ptxas` 12.8.61 和 `nvdisasm` 12.8.55）。两项工具的版本均与存档一致时，重建测试会在仅含 `ptx/` 和 `research/` 的干净目录中重建 8 个探测内核。若 PATH 中有兼容的 `nvdisasm`，测试还会检查原始指令字及 cubin 中目标 PC 处的指令。单独生成指令字或内核时可加 `--verify` 核对。

独立 CUDA 示例 `kernels/cuda/mma.cu` 的编译与设备要求见上文的 CUDA 对照验证说明。

这是独立研究项目，与 NVIDIA 无官方隶属关系。
