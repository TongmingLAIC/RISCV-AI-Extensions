# RISCV-AI-Extensions

[![License – Academic Research Only](docs/license.svg)](LICENSE)

[中文](README.zh.md) · [Lab guide](docs/PROCESS.en.md) · [Results](docs/RESULTS.md) · [PTX](ptx/) · [Research code](research/) · [Assembler](tensor_asm.py)

**Which aspects of matrix multiply-accumulate should a RISC-V AI extension specify, and which can hardware designers choose?**

Even for the same operation, `D = A × B + C`, the result can depend on input precision, how the instruction interprets sparse metadata and where it applies scale factors. Drawing on a library of Tensor Core instruction features from five generations of NVIDIA GPUs, this project compares PTX source, SASS machine instructions and GPU outputs to study **design methods and instruction primitives for RISC-V AI extensions**.

The findings are intended to help the RISC-V community refine industry and national standards for AI instruction extensions in China and contribute to the development and revision of international standards.

> **This project is for academic research purposes only.**
>
> The [Academic Research License](LICENSE) permits non-commercial academic research and replication. Retain the original notices and cite the project in publications. Commercial use requires prior written permission from the relevant rights holders.

## What does bit 74 change on the H100?

On the NVIDIA H100, the 128-bit encodings of `HGMMA.SP.64x8x32.F32` and `HGMMA.SP.REGOFFSET.64x8x32.F32` differ only at bit 74, with the least significant bit numbered 0.

In the [H100 comparison](gpu_check.py), the two forms received identical input bytes in each test. They agreed on two inputs and differed on the third. Each value below was the same for all 512 output components of the corresponding run, as verified against the [recorded GPU digests](gpu_results.json).

| Input | Standard form | `REGOFFSET` |
|---|---:|---:|
| `unit` · uniform positive values | 19 | 19 |
| `signed` · includes negative values | −34 | −34 |
| `layout` · nonuniform B and metadata | 19 | 11 |

**The two forms differ in how they index sparse metadata.** With the tested descriptors and register bindings, both use the same A indices, candidate B indices and C index for each of the 512 outputs. The sparse metadata `E` selects 2 of every 4 candidate B elements.

For `unit` and `signed`, the candidate B values within a group are all equal, so the choice of positions does not affect the sum. For `layout`, each group contains `[1, 1, 0, 0]`. In the third group of products for `D[0]`, the standard form reads `E[2]` (value `0x4`) and selects both ones. `REGOFFSET` reads `E[16]` (value `0xE`) and selects both zeros.

In this input, each A element is 1 and each C element is 3. All 8 groups contribute to each output in the standard form, giving `3 + 8 × 2 = 19`. With `REGOFFSET`, only 4 groups contribute, giving `3 + 4 × 2 = 11`.

### Inspect the encoding and the output routes offline

Run these commands from the repository root with Python 3.10 or later. They use only the standard library and need neither CUDA nor a GPU.

```bash
python demo.py
python gpu_check.py --offline
python -m research replay
```

`demo.py` compares the two H100 cubins byte by byte. The only difference is at byte offset 9 within the instruction, where the XOR is `0x04`. In the little-endian instruction word, this gives bit `9 × 8 + 2 = 74`. `gpu_check.py --offline` reconstructs the reference outputs for the inputs in the table and compares their hashes with the GPU records.

`replay` derives the output routes from archived compiler records and raw GPU outputs. Open `build/replay/index.html`, set **Lane** and **Component** to 0 and switch between the two H100 forms. Compare the third group under `D[0]` to see which metadata index each form reads. The report also includes the compiler matrix, a 128-bit map and candidate groups.

## Seven instruction forms across five GPU generations

The RTX 3090 examples show what changes when a dense operation gains sparse metadata. The H100 pair isolates a difference in how that metadata is indexed. The RTX 6000D example adds scale factors to the comparison.

| GPU | Target | SASS mnemonic | Feature to compare |
|---|---|---|---|
| Tesla V100S | `sm70` | `HMMA.884.F32.F32.STEP0` | First step in a multi-instruction sequence |
| RTX 2080 Ti | `sm75` | `IMMA.8816.S8.S8` | Signed 8-bit inputs and 32-bit integer accumulation |
| RTX 3090 | `sm86` | `HMMA.16816.F32` | FP16 inputs and FP32 accumulation |
| RTX 3090 | `sm86` | `HMMA.SP.16816.F32` | Sparse metadata at the same tile shape |
| H100 | `sm90a` | `HGMMA.SP.64x8x32.F32` | Sparse operation across 128 threads |
| H100 | `sm90a` | `HGMMA.SP.REGOFFSET.64x8x32.F32` | Bit 74 distinguishes two metadata index mappings in this pair |
| RTX 6000D | `sm120a` | `MXQMMA.SF.16832.F32.S2_6.S2_6.E8` | Scaled Q2.6 inputs and FP32 accumulation |

> **Public scope**
>
> The full research catalog covers Volta, Turing, Ampere, Hopper and Blackwell. It contains **2,099** distinct pairs of target architecture and full mnemonic. A mnemonic on two architectures counts twice. The repository includes **7 representative forms** and the code to generate and verify them. The public sample alone cannot establish the full count. Contact us for the complete catalog, encoding rules and experimental archives.

## From PTX source to GPU results

**Which forms did the compiler emit?** Across 6 PTX programs and 5 targets, the compiler accepted 17 of the 30 combinations. The compiled entry points contained 5 of the 7 public SASS mnemonics on their respective targets. Single-bit scans identified the other 2 forms. Flipping bit 74 in the H100 reference instruction yielded `REGOFFSET`, and flipping bit 2 in the RTX 6000D reference instruction yielded `S2_6`.

**Can the inferred input indices predict new outputs?** The 5,653 probes identified input mappings for 1,536 output components. Each of the 7 forms then ran on 3 inputs held out of the inference process. Across these 21 runs, there were **0 mismatches among 4,608 output components** when comparing predictions with recorded GPU values.

The [published results](docs/RESULTS.md) cover the tested devices, toolchain, operand bindings and inputs. A compiler rejection for one source and target combination does not establish whether the hardware supports the operation. Rounding boundaries, overflow and NaN behavior require separate tests.

### Where to find the evidence

The files below are relative to `build/replay/` after offline replay.

| Question | Method | Files |
|---|---|---|
| Which instructions did the compiler emit for each target? | Compare the instruction bytes in each ELF file with the disassembly of its entry point. | `census.csv` |
| Which bits affect decoding? | For each reference instruction, sweep all 4,096 values of the low 12 bits (bits 0–11) with the other bits fixed. Separately, flip each of the 128 bits once, starting from the original word each time. | `bits.csv`, `fields.csv` |
| Which candidates share a form? | Deduplicate instruction words, group them by mnemonic and operands, then compare them with compiler output. | `families.csv`, `candidates.csv` |
| Which inputs contribute to each output? | Infer the input indices from probe responses and check the predictions on held-out inputs. | `routes/`, `hopper_metadata.csv`, `holdouts.csv` |
| Can the kernels be reconstructed? | Rebuild 8 kernels from 6 ELF templates, including an extra RTX 6000D register binding, and compare their hashes with the GPU records. | `kernels.csv`, `kernels/` |

### Rebuild from source

Put the CUDA 12.8 tools `ptxas` and `nvdisasm` on PATH. The two commands below run independently.

```bash
python -m research derive
python -m research build
```

`derive` needs only the `ptx/` and `research/` directories. `build` also compares the reconstructed kernels with the public assembler output and the recorded kernel hashes, then analyzes archived GPU measurements. To collect fresh measurements, run `python3 -m research capture --device 0` on each matching Linux GPU host. See the [lab guide](docs/PROCESS.en.md) for the procedure and data format.

## Comparing GPU outputs with a CPU reference

Do the generated kernels write the expected bytes across the entire output buffer? Each of the 7 forms ran with `unit` and `signed` inputs. The two H100 forms also ran on `layout`, and the RTX 6000D ran one extra case with a custom register binding. **All 17 full-buffer comparisons passed**, covering 4,224 arithmetic outputs.

| Tested GPU | Compute capability | Driver API | Forms | Launches | Arithmetic outputs |
|---|---|---|---:|---:|---:|
| Tesla V100S | 7.0 | 12.2 | 1 | 2 | 128 |
| RTX 2080 Ti | 7.5 | 13.2 | 1 | 2 | 128 |
| RTX 3090 | 8.6 | 13.2 | 2 | 4 | 512 |
| H100 80GB HBM3 | 9.0 | 13.0 | 2 | 6 | 3,072 |
| RTX 6000D | 12.0 | 13.2 | 1 | 3 | 384 |
| Total | | | 7 | 17 | 4,224 |

These 17 launches are separate from the 5,653 probes and 21 held-out runs used to study input mappings. The GPU models and driver API versions describe the recorded runs. Other devices, drivers, register bindings and inputs require separate checks.

`python gpu_check.py --offline` checks the kernel, input and output hashes in [gpu_results.json](gpu_results.json) for all five targets. GitHub Actions runs only offline checks.

### Running on matching GPUs

Each device runs only the examples for its compute capability. To reproduce the table, run the command below on all 5 matching targets. Each Linux host needs a working NVIDIA driver and Python 3.10 or later. The checker calls `libcuda.so.1` through ctypes and needs no NumPy, PyTorch, private data or server configuration.

```bash
python3 gpu_check.py --device 0
```

The device number is the index in the list of GPUs visible to CUDA. The checker detects the compute capability, generates the matching cubins locally, verifies their SHA-256 digests and launches each kernel with one block. It compares every output byte with the CPU reference. Add `--json` for details. An unsupported target, a driver error or a mismatch produces a nonzero exit code.

## Generating instructions and checking Q2.6 arithmetic

How does a byte in a Blackwell input fragment contribute to an FP32 result? The RTX 6000D example uses signed Q2.6 inputs and separate scale bytes. The following commands list the public forms, print the RTX 6000D instruction word and generate a dense Ampere kernel. They run offline with Python 3.10 or later and its standard library.

```bash
python tensor_asm.py --list
python tensor_asm.py --arch sm120a --input q2.6
python tensor_asm.py --arch sm86 --shape 16x8x16 --input fp16 --acc fp32 --dense -o dense.cubin
```

The second command prints the default RTX 6000D encoding as a 128-bit integer and as the little-endian byte sequence used in a binary file.

```text
128-bit 0x004fde0000003e087110000e0404747e
LE      7e7404040e001071083e000000de4f00
```

For a **custom register binding** on the same GPU, `python demo.py` reconstructs the kernel, inputs and expected outputs offline. Both A and B contain `0x40`, which represents 1 in Q2.6. Each scale byte is 127, giving a scale factor of 1. With an initial accumulator of 3, each of the 128 FP32 outputs is `32 × 1 × 1 + 3 = 35`.

For this binding and input, the SHA-256 digests of the reconstructed kernel, input and expected output match the [RTX 6000D record](blackwell_check.json). The comparison covers the entire buffers, including the remaining registers.

## Checking dense matrix indexing with CUDA

If every element in a matrix has the same value, reading the wrong position can still give the expected result. How can we check that every thread uses the right matrix indices?

[kernels/cuda/mma.cu](kernels/cuda/mma.cu) runs the same `mma.sync` variant as [ampere_dense.ptx](ptx/ampere_dense.ptx) on a logical matrix tile. One warp computes `D = A × B + C` with FP16 inputs A (16 × 16) and B (16 × 8), and FP32 C and D (16 × 8). Each lane packs its input fragments and writes four results. The CPU checks all 128 outputs using ordinary matrix indexing.

The `unit` and `signed` cases reuse the dense inputs from [gpu_check.py](gpu_check.py) and should produce 19 and −34 respectively at every position. The dense `layout` case varies A, B and C by position to expose indexing errors. All 3 cases use exactly representable inputs and results, so the program can compare each output for equality.

Use a GPU with compute capability 8.0 or later and a CUDA toolkit that supports the device and host compiler. From the repository root, run the following commands with the GPU visible to `nvcc`.

```bash
nvcc -std=c++17 -O2 -arch=native kernels/cuda/mma.cu -o mma_check
./mma_check
```

On Windows, use a Visual Studio x64 developer shell, name the output `mma_check.exe` and run `.\mma_check.exe`. A passing run prints `128/128 outputs match` for each case. A mismatch or CUDA error produces a nonzero exit code.

To inspect the Ampere target offline, compile the same source for `sm_86` and look for `HMMA.16816.F32` in the disassembly. The compiler chooses the register numbers.

```bash
nvcc -std=c++17 -O2 -arch=sm_86 -cubin kernels/cuda/mma.cu -o mma_sm86.cubin
nvdisasm -c mma_sm86.cubin
```

## Implications for RISC-V AI extensions

The H100 example suggests a test for a proposed sparse instruction. Given the same matrix fragments and metadata, can two implementers use the specification to identify the same elements for each output? For low-precision operations like the RTX 6000D example, the specification also needs to explain which scale applies to each input and how scaled products enter the accumulator.

A specification can define element selection, numeric interpretation and accumulation while leaving the internal register layout to each implementation. The bit positions and register bindings here describe the tested NVIDIA instructions. They do not prescribe a RISC-V encoding.

## Generating instruction words and probe kernels

### Python interface

The Ampere example below checks that the generated kernel contains the requested instruction. It generates a 16-byte instruction word and a complete cubin in separate calls, then compares the word with the bytes at the reported offset.

To import `Assembler`, add the repository root to the Python module search path. Keep `examples.json`, `blackwell_check.json` and the `templates/` directory alongside `tensor_asm.py`. The separate `gpu_check.py --offline` command also reads `gpu_results.json`.

```python
from tensor_asm import Assembler

asm = Assembler()
row = asm.select("sm86", shape="16x8x16", input="fp16", acc="fp32", sparse=False)
word, _ = asm.generate(row["arch"], row["name"])
kernel, info = asm.generate(row["arch"], row["name"], cubin=True)
assert kernel[info["offset"]:info["offset"] + 16] == word
print(info["abi"])
```

### Instruction selection and register bindings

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
- The H100 examples use fixed shared-memory descriptors and register bindings. The other examples support register changes within their operand constraints. New bindings need independent numerical validation.

### Kernel interface

The six ELF templates in `templates/` have a 16-byte zero-filled instruction slot. The assembler fills it with the newly encoded word. The Ampere pair shares a template, as does the Hopper pair. Blackwell has separate templates for default and custom bindings.

Generated probe kernels use the entry point `tensor_probe(dst, src)` with two independent 64-bit device pointers. Launch one block with zero dynamic shared memory. The buffers contain physical fragments. The CLI includes `abi.threads`, `abi.src_bytes` and `abi.dst_bytes` in JSON only when generating a cubin. For example, run `python tensor_asm.py -a sm90a --metadata regoffset -o hopper.cubin --json`.

| Template suffix | Buffer layout |
|---|---|
| `-frame` | 32 threads, 512 bytes each. Register Rr of thread t is at byte offset `512*t + 4*(r-8)` in both buffers, for R8 through R135 |
| `sm90a-probe` | 128 threads. A occupies the first 2,048 bytes, followed by 512 bytes of B. Each thread then has 16 bytes of C and 4 bytes of metadata. Output is 16 bytes per thread |
| `sm120a-probe` | 32 threads, 80 input bytes per thread. A, B, C and the two scale words start at offsets 0, 16, 32, 68 and 72. Output is 16 bytes per thread |

## Test coverage and tool versions

The test suite covers the 7 public SASS forms. It checks instruction selection, byte order, register changes, ELF parsing, instruction addresses after a decode failure, corrupted files and held-out predictions.

```bash
python -m unittest -v
```

The reference toolchain for the 7 forms is CUDA 12.8 (`ptxas` 12.8.61 and `nvdisasm` 12.8.55). When both versions match the archive, the reconstruction test rebuilds 8 probe kernels in a clean directory containing only `ptx/` and `research/`. A compatible `nvdisasm` on PATH also enables checks of the raw words and the instructions at the target PCs in the cubins. Use `--verify` to check an individual instruction or kernel.

The standalone CUDA example `kernels/cuda/mma.cu` has its own build and device requirements, described in the CUDA section above.

This is an independent research project with no official affiliation with NVIDIA.
