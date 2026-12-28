# RISCV-AI-Extensions

[![License – Academic Research Only](docs/license.svg)](LICENSE)

This project draws on a library of Tensor Core instruction features from five generations of NVIDIA GPUs to study **design methods and instruction primitives for AI extensions in the RISC-V community**. We aim to help improve industry and national standards for AI instruction extensions in China and to provide experimental evidence for developing and revising international standards.

> **This project is for academic research purposes only.**
>
> The [Academic Research License](LICENSE) permits non-commercial academic research and replication. Retain the original notices and cite the project in publications. Commercial use requires prior written permission from the relevant rights holders.

[中文](README.zh.md) · [Lab guide](docs/PROCESS.en.md) · [Results](docs/RESULTS.md) · [PTX](ptx/) · [Research code](research/) · [Assembler](tensor_asm.py)

This repository shows how to extract and verify instruction features using PTX source, SASS machine instructions and measurements from physical GPUs. Using matrix multiply-accumulate operations, we compare how different architectures handle input precision, sparsity metadata and scale factors. The RISC-V community can use these results to discuss which behaviors the instruction specification should define and which details hardware implementers can choose.

> **Public scope**
>
> We have built and maintain the **complete instruction library for this study**. It contains **2,099** distinct combinations of target architecture and full instruction mnemonic across Volta, Turing, Ampere, Hopper and Blackwell. This repository includes only **7 representative examples** and the code to generate and verify them. Please contact us for the complete instruction catalog, the full set of encoding rules and the experimental archives.

## Follow an instruction from PTX to hardware

In our H100 experiment, the 128-bit instruction encodings of `HGMMA.SP.64x8x32.F32` and `HGMMA.SP.REGOFFSET.64x8x32.F32` differ only at bit 74, with the least significant bit numbered 0. For the descriptors and register bindings we tested, both forms use the same A indices, candidate B indices and C index for each of the 512 output components. The mapping of sparse metadata indices differs. To compare the two forms in the interactive report, keep **Lane** and **Component** the same when switching between them.

| Stage | Experiment | Outputs |
|---|---|---|
| Compilation | Compile six PTX sources for five targets and match ELF bytes with disassembly | `census.csv` |
| Encoding | For each reference instruction, sweep all 4,096 values of the low 12 bits (bits 0–11) with the remaining bits fixed. Separately, flip each of the 128 bits once, starting from the original encoding each time. | `bits.csv`, `fields.csv` |
| Grouping | Deduplicate words, group printed operands and mnemonics, and check compiler evidence | `families.csv`, `candidates.csv` |
| Device measurements | Infer 1,536 output routes from 5,653 probes and evaluate 21 held-out inputs | `routes/`, `hopper_metadata.csv`, `holdouts.csv` |
| Construction | Rebuild six ELF templates and eight kernels including one extra register binding | `kernels.csv`, `kernels/` |

**Start offline** with Python 3.10 or newer and the standard library.

```bash
python -m research replay
```

Open `build/replay/index.html` to explore the compiler matrix, 128-bit map, candidate groups and individual output routes. Replay uses the archived compiler records and raw GPU outputs to infer the routes again. We tested three held-out inputs for each of the seven instruction forms. Across these 21 runs, we found zero mismatches when comparing the predicted and recorded GPU values for 4,608 output components.

**Rebuild from source** with CUDA 12.8 `ptxas` and `nvdisasm` on PATH. Each command can run independently.

```bash
python -m research derive
python -m research build
```

`derive` requires only the `ptx/` and `research/` directories. `build` also checks the new kernels against the public encoder and device hashes, then analyzes archived measurements. For fresh measurements run `python3 -m research capture --device 0` on each matching Linux GPU. See the [lab guide](docs/PROCESS.en.md) for the procedure and data format.

Of the seven public SASS forms, five appeared in the compiler output for the six PTX controls on their respective targets. We identified the other two through single-bit scans. Flipping bit 74 of the H100 reference instruction yielded `REGOFFSET`, and flipping bit 2 of the RTX 6000D reference instruction yielded `S2_6`. The full candidate list is private, so the catalog count of 2,099 cannot be recomputed from the public sample.

## Generate instructions

Use Python 3.10 or later. Assembly and the offline experiments require only the standard library. Both run on machines without CUDA or a GPU.

```bash
python tensor_asm.py --list
python tensor_asm.py --arch sm120a --input q2.6
python tensor_asm.py --arch sm86 --shape 16x8x16 --input fp16 --acc fp32 --dense -o dense.cubin
python demo.py
python gpu_check.py --offline
```

The second command selects the RTX 6000D example. The first line below is the integer value, and the second is the byte order in the output file.

```text
128-bit 0x004fde0000003e087110000e0404747e
LE      7e7404040e001071083e000000de4f00
```

## Seven examples

| GPU | Target | Published instruction | What to look for |
|---|---|---|---|
| Tesla V100S | `sm70` | `HMMA.884.F32.F32.STEP0` | First step in a multi-instruction sequence |
| RTX 2080 Ti | `sm75` | `IMMA.8816.S8.S8` | Signed 8-bit inputs and 32-bit integer accumulation |
| RTX 3090 | `sm86` | `HMMA.16816.F32` | FP16 inputs and FP32 accumulation |
| RTX 3090 | `sm86` | `HMMA.SP.16816.F32` | Sparse metadata at the same tile shape |
| H100 | `sm90a` | `HGMMA.SP.64x8x32.F32` | Sparse operation across 128 threads |
| H100 | `sm90a` | `HGMMA.SP.REGOFFSET.64x8x32.F32` | One bit changes the metadata layout |
| RTX 6000D | `sm120a` | `MXQMMA.SF.16832.F32.S2_6.S2_6.E8` | Scaled Q2.6 inputs and FP32 accumulation |

## Check the dense example with CUDA

[kernels/cuda/mma.cu](kernels/cuda/mma.cu) runs the same `mma.sync` variant as [ampere_dense.ptx](ptx/ampere_dense.ptx) on a logical matrix tile. One warp computes `D = A × B + C` with FP16 inputs A (16 × 16) and B (16 × 8), and FP32 C and D (16 × 8). Each lane packs its input fragments and writes four results. The CPU checks all 128 outputs using ordinary matrix indexing.

Use a GPU with compute capability 8.0 or later and a CUDA toolkit that supports the device and host compiler. From the repository root, run the following commands with the GPU visible to `nvcc`.

```bash
nvcc -std=c++17 -O2 -arch=native kernels/cuda/mma.cu -o mma_check
./mma_check
```

On Windows, use a Visual Studio x64 developer shell, name the output `mma_check.exe` and run `.\mma_check.exe`. The `unit` and `signed` cases reuse the dense inputs from [gpu_check.py](gpu_check.py) and give 19 and −34 respectively at every position. The `layout` case varies A, B and C to expose indexing errors. These small binary fractions allow exact comparison. A passing run prints `128/128 outputs match` for each case. Any mismatch or CUDA error returns a nonzero exit code.

To inspect the Ampere target offline, compile the same source for `sm_86` and look for `HMMA.16816.F32` in the disassembly. The compiler chooses the register numbers.

```bash
nvcc -std=c++17 -O2 -arch=sm_86 -cubin kernels/cuda/mma.cu -o mma_sm86.cubin
nvdisasm -c mma_sm86.cubin
```

## Reproduce on physical GPUs

Run this on a Linux host with a matching GPU, a working NVIDIA driver and Python 3.10 or newer. The checker calls `libcuda.so.1` through ctypes. It needs no NumPy, PyTorch, private records or server configuration.

```bash
python3 gpu_check.py --device 0
```

The ordinal refers to the CUDA-visible device. The checker detects its compute capability, generates the matching cubins locally, verifies their SHA-256 digests and runs each kernel with one block. It reads back every output byte and compares it with a CPU reference. Add `--json` for detailed results. Unsupported targets, driver errors and mismatches produce a nonzero exit code.

Each device runs only its own examples. To reproduce the whole table, run the command on each of the five matching targets. The driver API versions below describe the tested environments.

| Tested GPU | Compute capability | Driver API | Forms | Launches | Arithmetic outputs |
|---|---|---|---:|---:|---:|
| Tesla V100S | 7.0 | 12.2 | 1 | 2 | 128 |
| RTX 2080 Ti | 7.5 | 13.2 | 1 | 2 | 128 |
| RTX 3090 | 8.6 | 13.2 | 2 | 4 | 512 |
| H100 80GB HBM3 | 9.0 | 13.0 | 2 | 6 | 3,072 |
| RTX 6000D | 12.0 | 13.2 | 1 | 3 | 384 |
| Total | | | 7 | 17 | 4,224 |

Each form ran with unit inputs and a second case including negative values. Both H100 variants also received the same nonuniform buffers. The standard layout produced 19 in all 512 outputs, and the REGOFFSET layout produced 11 in all 512. The RTX 6000D also ran one custom binding. All 17 comparisons passed. See [gpu_results.json](gpu_results.json) for the devices and hashes of the inputs, outputs and cubins.

`python gpu_check.py --offline` regenerates the kernels, inputs and reference outputs and compares them with archived digests. GitHub Actions runs offline checks only. The 17 full-buffer checks in the table are counted separately from the probes used to infer output routes and the runs on held-out inputs. Other devices, drivers, bindings and input values need separate validation.

## Two reproducible observations

**Bit 74 on Hopper.** Run `python demo.py` to compare both H100 cubins byte by byte. Only one byte differs, with an XOR of `0x04` at byte offset 9 within the instruction. Counting from bit zero of the little-endian word gives `9 × 8 + 2 = 74`. This offline check establishes the encoding difference. Separate H100 experiments with nonuniform inputs showed how the two layouts affect computation.

**A numerical check on Blackwell.** The same script reconstructs the custom kernel, input and expected output from an RTX 6000D experiment. Each Q2.6 input byte is `0x40`, representing 1. Scale bytes are 127 and the accumulator starts at 3. Each output should equal `32 × 1 × 1 + 3 = 35`. The script compares complete buffer hashes against the [recorded GPU digests](blackwell_check.json), covering 128 FP32 outputs and all remaining registers. It runs offline.

## Usage

To use `Assembler` from Python, add the repository root to the module search path. Keep `examples.json`, `blackwell_check.json` and the `templates/` directory alongside `tensor_asm.py`. The separate `gpu_check.py --offline` check also reads `gpu_results.json`. The example below returns a 16-byte instruction word, a complete cubin and its interface metadata.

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
# Inspect both H100 metadata layouts and select one.
python tensor_asm.py -a sm90a --sparse --list
python tensor_asm.py -a sm90a --metadata regoffset -o hopper.bin

# Supply SASS directly or override registers after selecting by operation.
python tensor_asm.py -a sm86 -i "HMMA.16816.F32 R8, R12, R16, R20" -o ampere.cubin
python tensor_asm.py -a sm120a --input q2.6 --operands "R8,R12,R16,R20,R24,R28,URZ" -o scaled.cubin --json
```

- Filters search the seven examples. A missing or ambiguous match stops generation. Use `--list` to inspect the alternatives. `--shape` describes the instruction tile. Larger problems require separate tiling.
- Choose `.bin` for 16 raw bytes, `.hex` for the integer, `.json` for word metadata or `.cubin` for a probe kernel. Existing files are preserved.
- `--json` prints metadata to standard output. Use `-o <name>.cubin` to generate a probe kernel. The tool then compares the SHA-256 digest of the entire cubin with the recorded digests. `hardware_match` is `default` for a matching default kernel, `blackwell_check` for the extra Blackwell register binding and `null` if neither matches. For instruction-word output, the tool skips the kernel comparison and also reports `null`.
- Hopper examples use fixed descriptors and bindings. The other examples support register changes within their operand constraints. New bindings need independent numerical validation.

### Kernel interface

The six ELF templates in `templates/` have a 16-byte zero-filled instruction slot. The assembler fills it with the newly encoded word. The Ampere pair shares a template, as does the Hopper pair. Blackwell has separate templates for default and custom bindings.

Generated probe kernels use the entry point `tensor_probe(dst, src)` with two independent 64-bit device pointers. Launch one block with zero dynamic shared memory. The buffers contain physical fragments. The CLI includes `abi.threads`, `abi.src_bytes` and `abi.dst_bytes` in JSON only when generating a cubin. For example, run `python tensor_asm.py -a sm90a --metadata regoffset -o hopper.cubin --json`.

| Template suffix | Buffer layout |
|---|---|
| `-frame` | 32 threads, 512 bytes each. Register Rr of thread t is at byte offset `512*t + 4*(r-8)` in both buffers, for R8 through R135 |
| `sm90a-probe` | 128 threads. A occupies the first 2,048 bytes, followed by 512 bytes of B. Each thread then has 16 bytes of C and 4 bytes of metadata. Output is 16 bytes per thread |
| `sm120a-probe` | 32 threads, 80 input bytes per thread. A, B, C and the two scale words start at offsets 0, 16, 32, 68 and 72. Output is 16 bytes per thread |

## Method and tests

We compiled PTX to establish a baseline, scanned candidate encodings, checked the disassembly and measured how physical GPUs responded to controlled inputs. Our full research catalog contains 2,099 distinct pairs of target architecture and full instruction mnemonic. The same mnemonic on two architectures counts twice. The public experiments cover seven selected instruction forms. The results apply only to the devices, toolchains, operand bindings and inputs tested.

```bash
python -m unittest -v
```

The tests cover the public catalog, instruction selection, byte order, register changes, ELF parsing, decoder gaps, corrupted files and held-out predictions. We verified the seven public SASS forms with CUDA 12.8 (`ptxas` 12.8.61 and `nvdisasm` 12.8.55). When both versions match the archive, the reconstruction test rebuilds eight probe kernels in a clean directory containing only `ptx/` and `research/`. A compatible `nvdisasm` on PATH also enables checks of the raw instruction words and the instructions at the target PCs in the cubins. Use `--verify` to check a single generation. See the CUDA cross-check section above for the separate build requirements of `kernels/cuda/mma.cu`.

This is an independent research project with no official affiliation with NVIDIA.
