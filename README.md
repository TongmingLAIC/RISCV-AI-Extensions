# RISCV-AI-Extensions

[![License – Academic Research Only](docs/license.svg)](LICENSE)

[中文](README.zh.md) · [Lab guide](docs/PROCESS.en.md) · [Results](docs/RESULTS.md) · [PTX](ptx/) · [Research code](research/) · [Assembler](tensor_asm.py)

**This project studies design methods and instruction primitives for RISC-V AI extensions.** It uses matrix multiply-accumulate to distinguish the behavior that software relies on from internal implementation details that hardware designers can choose.

The study draws on a library of Tensor Core instruction features from five generations of NVIDIA GPUs. It compares PTX source code, SASS machine instructions and GPU outputs to examine the effects of input precision, sparse metadata mapping and scale factors on `D = A × B + C`.

The results provide experimental evidence for RISC-V community discussions on instruction design. The project aims to help refine industry and national standards for AI instruction extensions in China and inform the development and revision of international standards.

> **This project is for academic research purposes only.**
>
> The [Academic Research License](LICENSE) permits non-commercial academic research and replication. Retain the original notices and cite the project in publications. Commercial use requires prior written permission from the relevant rights holders.

## Bit 74 and sparse metadata indexing on the H100

In the NVIDIA H100 example, the 128-bit encodings of `HGMMA.SP.64x8x32.F32` (standard form) and `HGMMA.SP.REGOFFSET.64x8x32.F32` differ only at bit 74. The least significant bit is numbered 0.

The [H100 comparison](gpu_check.py) supplies identical input bytes to both forms within each test case. Their outputs match for `unit` and `signed` but differ for `layout`. Each result in the table is the common value of all 512 output components in that run. The [GPU records](gpu_results.json) store hashes of the complete output buffers.

| Input | Standard form | `REGOFFSET` |
|---|---:|---:|
| `unit` · A = 1, B = 1, C = 3 | 19 | 19 |
| `signed` · A = −1, B = 2, C = −2 | −34 | −34 |
| `layout` · B and metadata vary by position | 19 | 11 |

**The two forms use different sparse metadata index mappings.** For the descriptors and register bindings tested, the A indices, candidate B indices and C index agree between the two forms for each of the 512 outputs. The sparse metadata `E` selects 2 of every 4 candidate B elements. The indices of `D` and `E` below start at 0.

For `unit` and `signed`, the candidate B values within a group are all equal, so the choice of positions does not affect the sum. For `layout`, each group contains `[1, 1, 0, 0]`. In the third group of products for `D[0]`, the standard form reads `E[2]` (value `0x4`) and selects both ones. `REGOFFSET` reads `E[16]` (value `0xE`) and selects both zeros.

For `layout`, every element of A is 1 and every element of C is 3. In the standard form, all 8 groups contribute nonzero products to each output, giving `3 + 8 × 2 = 19`. With `REGOFFSET`, only 4 groups contribute nonzero products, giving `3 + 4 × 2 = 11`.

### Inspect the encoding and the output routes offline

Run these commands from the repository root with Python 3.10 or later. They use only the standard library and need neither CUDA nor a GPU.

```bash
python demo.py
python gpu_check.py --offline
python -m research replay
```

`demo.py` compares the two H100 cubins byte by byte. Only the byte at offset 9 within the instruction differs. The two byte values have an XOR of `0x04`, so the differing bit in the little-endian word is `9 × 8 + 2 = 74`. For the inputs in the table, `gpu_check.py --offline` regenerates the CPU reference outputs and compares their hashes with the recorded GPU output hashes.

`replay` reconstructs the computation for each output component from archived compiler records and raw GPU outputs. In `build/replay/index.html`, set **Lane** and **Component** to 0 and switch between the two H100 forms. For the third group of products under `D[0]`, the standard form shows `E[2]` and `REGOFFSET` shows `E[16]`. The report also includes a cross-architecture compilation matrix, a 128-bit scan map and candidate groups.

## Seven instruction forms across five GPU generations

The RTX 3090 examples compare dense and sparse matrix multiply-accumulate for the same tile shape. The H100 examples compare two sparse metadata index mappings. The RTX 6000D example illustrates the use of scale factors with Q2.6 inputs.

| GPU | Target | SASS mnemonic | Feature to compare |
|---|---|---|---|
| Tesla V100S | `sm70` | `HMMA.884.F32.F32.STEP0` | First step in a multi-instruction sequence |
| RTX 2080 Ti | `sm75` | `IMMA.8816.S8.S8` | Signed 8-bit inputs A and B with 32-bit integer accumulation |
| RTX 3090 | `sm86` | `HMMA.16816.F32` | FP16 inputs and FP32 accumulation |
| RTX 3090 | `sm86` | `HMMA.SP.16816.F32` | Sparse metadata at the same tile shape |
| H100 | `sm90a` | `HGMMA.SP.64x8x32.F32` | Sparse matrix multiply-accumulate across 128 threads |
| H100 | `sm90a` | `HGMMA.SP.REGOFFSET.64x8x32.F32` | Bit 74 distinguishes two metadata index mappings in this pair |
| RTX 6000D | `sm120a` | `MXQMMA.SF.16832.F32.S2_6.S2_6.E8` | Scaled Q2.6 inputs and FP32 accumulation |

> **Public scope**
>
> The full research catalog covers Volta, Turing, Ampere, Hopper and Blackwell. It contains **2,099** distinct pairs of target architecture and full mnemonic. A mnemonic on two architectures counts twice. The repository includes **7 representative forms** and the code to generate and verify them. The public sample alone cannot establish the full count. Contact us for the complete catalog, encoding rules and experimental archives.

## From PTX source to GPU results

**Of the 7 public SASS forms, 5 appeared in compiler output and 2 were identified through single-bit scans.** The compiler accepted 17 of the 30 combinations of 6 PTX programs and 5 target architectures. The 5 compiler-generated mnemonics appeared in the entry points for their respective targets. Flipping bit 74 of the H100 reference instruction yielded `REGOFFSET`, and flipping bit 2 of the RTX 6000D reference instruction yielded `S2_6`.

The 5,653 probes established input mappings for 1,536 output components. Each of the 7 forms was tested with 3 additional inputs excluded from the mapping analysis. Across these 21 held-out runs, comparing predicted values with recorded GPU values yielded **0 mismatches among 4,608 output components**.

The [published results](docs/RESULTS.md) apply only to the devices, toolchain, operand bindings and inputs tested. A compiler rejection shows only that a particular source and target combination failed to compile with that toolchain. Assessing hardware support requires additional evidence. Rounding boundaries, overflow and NaN behavior require separate tests.

### Verification methods and output files

The files below are relative to `build/replay/` after offline replay.

| Analysis | Method | Files |
|---|---|---|
| Compiler output by target | Compare the instruction bytes in each ELF file with the disassembly of its entry point. | `census.csv` |
| Instruction encoding | For each reference instruction, sweep all 4,096 values of the low 12 bits (bits 0–11) with the other bits fixed. Separately, flip each of the 128 bits once, starting from the original word each time. | `bits.csv`, `fields.csv` |
| Candidate groups | Deduplicate instruction words, group them by the mnemonic and operands shown in the disassembly, then compare the mnemonics with compiler output. | `families.csv`, `candidates.csv` |
| Input mapping for each output | Infer the input indices from probe responses and check the predictions on held-out inputs. | `routes/`, `hopper_metadata.csv`, `holdouts.csv` |
| Kernel reconstruction | Rebuild 8 kernels from 6 ELF templates and compare their hashes with the GPU records. The 8 kernels cover 7 default bindings and 1 additional RTX 6000D register binding. | `kernels.csv`, `kernels/` |

### Rebuild from source

Put the CUDA 12.8 tools `ptxas` and `nvdisasm` on PATH. The two commands below run independently.

```bash
python -m research derive
python -m research build
```

`derive` needs only the `ptx/` and `research/` directories. `build` also compares the reconstructed kernels byte for byte with the public assembler output, checks their hashes against the GPU records and analyzes archived GPU outputs. Neither command launches a GPU kernel. To collect new measurements, run `python3 -m research capture --device 0` on each Linux host with a matching GPU. See the [lab guide](docs/PROCESS.en.md) for the procedure and data format.

## Comparing GPU outputs with a CPU reference

**All 17 GPU launches produced output buffers that matched the CPU reference byte for byte.** These comparisons covered 4,224 arithmetic output components. Each of the 7 instruction forms ran once with `unit` and once with `signed`. Both H100 forms also ran once with `layout`. The RTX 6000D ran one additional test with a custom register binding.

| Tested GPU | Compute capability | Driver API | Forms | Launches | Arithmetic outputs |
|---|---|---|---:|---:|---:|
| Tesla V100S | 7.0 | 12.2 | 1 | 2 | 128 |
| RTX 2080 Ti | 7.5 | 13.2 | 1 | 2 | 128 |
| RTX 3090 | 8.6 | 13.2 | 2 | 4 | 512 |
| H100 80GB HBM3 | 9.0 | 13.0 | 2 | 6 | 3,072 |
| RTX 6000D | 12.0 | 13.2 | 1 | 3 | 384 |
| Total | | | 7 | 17 | 4,224 |

The 17 GPU launches in this table are counted separately from the 17 successful compilations, the 5,653 probes used to infer input mappings and the 21 held-out runs used to test them. The GPU models and driver API versions describe the recorded runs. Other devices, drivers, register bindings and inputs require separate checks.

`python gpu_check.py --offline` checks the kernel, input and output hashes in [gpu_results.json](gpu_results.json) for all five targets. GitHub Actions runs only offline checks.

### Running on matching GPUs

Each device runs only the examples for its compute capability. To reproduce the table, run the command below on all 5 matching targets. Each Linux host needs a working NVIDIA driver and Python 3.10 or later. The checker calls `libcuda.so.1` through ctypes and needs no NumPy, PyTorch, private data or server configuration.

```bash
python3 gpu_check.py --device 0
```

The device number is the index in the list of GPUs visible to CUDA. The checker detects the compute capability, generates the matching cubins locally, verifies their SHA-256 digests and launches each kernel with one block. It compares every output byte with the CPU reference. Add `--json` for details. An unsupported target, a driver error or a mismatch produces a nonzero exit code.

## Generating instructions and checking Q2.6 arithmetic

The RTX 6000D (Blackwell) example uses signed Q2.6 inputs, separate scale bytes and FP32 accumulation. The commands below list the public forms, print the RTX 6000D instruction word and generate a dense Ampere matrix multiply-accumulate kernel, in that order. They run offline with Python 3.10 or later and its standard library.

```bash
python tensor_asm.py --list
python tensor_asm.py --arch sm120a --input q2.6
python tensor_asm.py --arch sm86 --shape 16x8x16 --input fp16 --acc fp32 --dense -o dense.cubin
```

The excerpt below shows two lines from the second command for the default RTX 6000D register binding. The first gives the 128-bit instruction word as a hexadecimal integer. The second gives its little-endian byte sequence.

```text
128-bit 0x004fde0000003e087110000e0404747e
LE      7e7404040e001071083e000000de4f00
```

For the RTX 6000D **custom register binding**, `python demo.py` reconstructs the kernel, inputs and expected outputs offline. Each input byte of A and B is `0x40`, representing 1 in Q2.6. Each scale byte is 127, giving a scale factor of 1. With an initial accumulator of 3, the expected value of each of the 128 FP32 outputs is `32 × 1 × 1 + 3 = 35`.

For this binding and input, the SHA-256 digests of the reconstructed kernel, input and expected output match the [RTX 6000D record](blackwell_check.json). The comparison covers the entire buffers, including the remaining registers.

## Checking dense matrix indexing with CUDA

Uniform inputs can hide indexing errors because reading a different element can give the same value. The CUDA example checks the mapping from thread registers to matrix elements by comparing GPU results with an independent CPU calculation.

[kernels/cuda/mma.cu](kernels/cuda/mma.cu) runs the same `mma.sync` variant as [ampere_dense.ptx](ptx/ampere_dense.ptx) on a logical matrix tile. One warp computes `D = A × B + C` with FP16 inputs A (16 × 16) and B (16 × 8), and FP32 C and D (16 × 8). Each lane packs its input fragments and writes four results. The CPU checks all 128 outputs using ordinary matrix indexing.

The `unit` and `signed` cases reuse the dense inputs from [gpu_check.py](gpu_check.py). The expected value at every position is 19 for `unit` and −34 for `signed`. The dense CUDA example and the sparse H100 example use different inputs under the name `layout`. The dense case varies A, B and C by position. All 3 dense cases use exactly representable inputs and results, allowing exact comparison.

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

The H100 example illustrates the importance of specifying element selection for sparse instructions. Given the same matrix fragments and metadata, independent implementations should select the same elements for each output component. The RTX 6000D example illustrates the need to specify the scale factor for each input and the order of scaling and accumulation in low-precision instructions.

These are design considerations for the RISC-V community. A specification can define element selection, numeric interpretation and accumulation while leaving the internal register layout to each implementation. The bit positions and register bindings described here apply only to the tested NVIDIA instructions and impose no requirements on RISC-V encodings.

## Generating instruction words and probe kernels

### Python interface

The Ampere example below generates a 16-byte instruction word and a complete cubin in separate calls. It then compares the word with the 16 bytes at the reported offset in the cubin.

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
- `.bin` stores 16 raw bytes, `.hex` stores the instruction word as a hexadecimal integer, `.json` stores instruction-word metadata and `.cubin` stores a probe kernel. The tool refuses to overwrite an existing file.
- `--json` prints metadata to standard output. With `-o <name>.cubin`, the tool compares the SHA-256 digest of the entire cubin with the recorded digests. In this mode, `hardware_match` is `default` for a matching default kernel, `blackwell_check` for the recorded custom Blackwell kernel and `null` if neither matches. For instruction-word output, `null` means the tool skipped the kernel comparison.
- The H100 examples use fixed shared-memory descriptors and register bindings. The other examples support register changes within their operand constraints. New bindings need independent numerical validation.

### Kernel interface

Each of the 6 ELF templates in `templates/` has a 16-byte instruction slot initialized to zero. The assembler fills the slot with the encoded instruction word. The two Ampere forms share a template, as do the two Hopper forms. Blackwell uses separate templates for the default and custom register bindings.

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
