# Reverse engineering Tensor Core instructions across five generations

[Scope](../README.en.md) · [中文](PROCESS.md) · [Reference results](RESULTS.md)

> **This project is for academic research purposes only.**

This experiment asks which instructions the compiler emits, which printed fields change when a bit flips and which changes predict actual GPU arithmetic. It follows seven forms from PTX controls to verified executable kernels.

## 1 Choose an experiment

Use Python 3.10 or later in the repository root. Python dependencies are limited to the standard library. Default output goes to `build/<command>/`. Use `--out` to keep runs separate.

| Command | External requirements | What runs |
|---|---|---|
| `python -m research replay` | None | Verify 21 input files, reconstruct kernels from archived compiler observations and infer routes from recorded device responses |
| `python -m research derive` | CUDA 12.8 binary tools | Compile, scan, group and reconstruct from source, then check each target PC by disassembly |
| `python -m research build` | Same tools | Run derive, check the encoder and measured kernel hashes, and analyze stored device outputs |
| `python3 -m research capture --device 0` | Linux, matching GPU and `libcuda.so.1` | Capture raw D values for that device and immediately run inference and held-out checks |

The reference tools are `ptxas V12.8.61` and `nvdisasm V12.8.55` on PATH. Check both with `--version`. They must cover all five targets from `sm_70` through `sm_120a`. Different versions may change lowering, registers or ELF bytes. Use a fresh output directory for each toolchain. `build` requires byte equality with the released templates and kernels. Neither `build` nor `replay` launches GPU code.

To verify independence, copy just [ptx/](../ptx/) and [research/](../research/) to a clean directory. Run the following there.

```bash
python -B -S -m research derive --out experiment
```

Inspect `experiment/compiler.json`, `experiment/templates/` and `experiment/kernels/`. No catalog, encoder, templates or stored measurements are needed as inputs. In the complete repository, `python -m unittest -v` runs this isolation test automatically when the matching tools are available.

## 2 P5 Establish compiler controls

[toolchain.py](../research/toolchain.py) varies the PTX `.target` declaration and the corresponding assembler flag while preserving the body. To inspect the Hopper control individually, run these commands.

```bash
ptxas -arch=sm_90a ptx/hopper.ptx -o hopper-control.cubin
nvdisasm -c -ndf -hex hopper-control.cubin
```

The ELF64 reader locates `.text.tensor_probe` via the section table. For each PC it converts both displayed 64-bit halves to 16 little-endian bytes and compares them against the file at section offset plus PC. Missing lines and inconsistencies stop the run.

The six controls on five targets give 30 rows in `census.csv`. In the archived run, 11 entry points contained one matrix instruction, two contained sequences, four contained calls and 13 compilations were rejected. A call classifies the entry as `helper` without tracing its callee. Compiler rejection alone says nothing definitive about hardware support. Inspect `compiler/<target>/` for PTX, cubins, disassembly or rejection logs.

The first matrix instruction on each control's original architecture supplies the seed. The Volta study isolates STEP0. The Blackwell PTX specifies block-scaled E4M3 inputs, providing a control for the subsequent Q2.6 experiment.

## 3 P6 Recover bit fields

[scan.py](../research/scan.py) treats each word `w` as a little-endian integer with bit 0 at the least significant end.

1. Hold the high 116 bits fixed and decode `(w & ~4095) | n` for `n` from 0 through 4095. This probes the low 12 bits. Other fields can also affect instruction selection.
2. Decode `w ^ (1 << i)` for each of 128 bits. When a bad address interrupts decoding, preserve that slot and retry the remaining words with their original indices.
3. Compare the printed mnemonic and operands. A register field is accepted only if eight consecutive bit flips each change the corresponding single bit of one register number.
4. Inspect `bits.csv`. For instance, `r1.3` denotes bit 3 of the second register operand. Other labels distinguish matrix mnemonic changes, non-matrix instructions, operand changes, decoder gaps and silent bits. A silent bit can still affect execution.

Twelve single-bit probes overlap the low-bit sweep, leaving 4,212 distinct words per control. The 25,272 control and word pairs include many instances of the same instruction.

In `fields.csv`, the first four register bytes begin at 16, 24, 32 and 64 for the Volta, Turing and dense Ampere examples. The sparse Ampere example adds an operand beginning at 40. The sixth Blackwell register field starts at 52. Hopper descriptors require separate treatment. The field table reports only complete byte observations.

## 4 P7 Group results by evidence

[group.py](../research/group.py) deduplicates machine words per control. Matching mnemonics and displayed operands define a text equivalence class. Hidden scheduling or reuse state may still differ. The program aggregates classes by full mnemonic and family and compares the names with compiler results on the same target.

`families.csv` contains aggregate counts. `candidates.csv` shows the seven selected forms and the PTX controls that emitted them. Five have compiler hits. The other two were selected by their target modifiers with the operand list held constant. The bit numbers came from the scan.

| Control | Observation | Independent device check |
|---|---|---|
| Hopper | Flipping bit 74 introduces REGOFFSET | Recover metadata indices for identical operand pairs |
| Blackwell | Flipping bit 2 produces two S2_6 inputs | Predict signed fixed-point products with both scale inputs and accumulation |

These searches target the published examples. A missing compiler hit applies only to the sampled PTX entry points. The offline scan never dispatches arbitrary words to a GPU. The [archive](../evidence/compiler.json) retains aggregate counts and the selected examples.

## 5 P8 Infer physical operand routes

[stimuli.py](../research/stimuli.py) assumes known shapes, value formats, kernel interfaces and register windows. The unknowns are the A, B and C indices contributing to each D output, along with any metadata and scale indices. [measure.py](../research/measure.py) verifies the hashes of the seven default bindings and records raw D bytes in launch order.

[infer.py](../research/infer.py) removes every `holdout/` record before inference.

1. Give each accumulator a distinct positive label and set both multiplicands to zero. The output labels must form a permutation of C.
2. Activate one physical B element at a time. Label each A position with its one-based index split into two base-64 digits across successive probes. Zero indicates no contribution. Account for the fixed-point scale on Blackwell.
3. For sparsity, recover complementary pairs with selectors `0x4` and `0xE`. Match pairs by A labels. Encode each metadata index bit with the two selectors and observe whether the sum is zero or two. The first quartet for output zero is `[0,1,4,5]` on RTX 3090 and `[0,1,2,3]` on H100.
4. Probe the two RTX 6000D scale inputs independently using exponent bytes 127 and 128. The measured binding uses 16 A scale positions and eight B scale positions. For signed input bytes the model is `D = C + sum(A × B) × 2^(SA + SB - 266)`. The exponent subtracts two biases of 127 and two six-bit fractional widths.
5. Check three held-out inputs per form using seeds 811, 1637 and 4129. The reference used 5,653 mapping launches and 21 held-out launches. All 4,608 held-out components matched exactly. The limited input ranges allow exact comparisons. Rounding boundaries, overflow, NaNs and arbitrary scheduling remain outside this test.

**Investigate bit 74.** Verify the single differing bit with `python demo.py`. Inspect `hopper_metadata.csv`. Comparing eight groups of products for each of 512 output components preserves all A, B and C indices while mapping the 512 used metadata indices bijectively. For example, standard index 1 maps to REGOFFSET index 8 in this layout.

### Collect fresh measurements

Run both commands from the public repository on each matching Linux GPU. With only one GPU, capture still analyzes its local forms and checks the holdouts.

```bash
python3 gpu_check.py --device 0
python3 -m research capture --device 0 --out build/fresh
```

The first command runs separate full-buffer checks, 17 across five targets. The second writes a new measurement file and refuses to overwrite an existing one. Gather `sm70.json.gz`, `sm75.json.gz`, `sm86.json.gz`, `sm90a.json.gz` and `sm120a.json.gz` in one `build/fresh/` directory.

```bash
python -m research replay --traces build/fresh --out build/fresh-report
```

For fresh compiler results as well, replace `replay` with `build`. Each capture includes the device, driver API, timestamp, digests and Base64-encoded D bytes ordered by launch, lane and component. Each item is a little-endian 32-bit integer on Turing or a 32-bit float elsewhere. The input digest covers the label, a zero byte, the four-byte little-endian length and the input bytes in sequence. Compare digests in `checks` across runs since timestamps differ.

## 6 P8.5 Rebuild executable kernels

[rebuild.py](../research/rebuild.py) applies the observed bit changes to the compiler controls and rebinds registers using the inferred byte positions. The harness explicitly specifies its register allocation, wait flags and scheduling. Four generic frames are compiled from generated PTX. Their loads and stores must agree for R8 through R135 before the central barrier becomes an instruction slot. Two specialized frames come from the Hopper and Blackwell controls.

Zero only the 16-byte slot in each template. Insert the constructed word and require one matching matrix instruction at the expected PC. `build` additionally generates the same binding with [tensor_asm.py](../tensor_asm.py), compares the entire cubin and checks its device hash. Seven defaults plus one custom RTX 6000D binding give eight kernels.

## 7 Audit the results

- Inspect `index.html` and `REPORT.md` or read `summary.json`. In `routes/*.json` the output index is `lane × components per lane + component`. Each dense `pairs` entry has A and B indices. Each sparse `groups` entry has two A indices, four possible B indices and a metadata index.
- [sha256.json](../evidence/sha256.json) detects missing or changed inputs. Check line endings and file versions first. For template differences, compare tool versions and disassembly under a fresh `derive` output directory. Prediction errors identify the input and first differing components.
- [Negative tests](../test_research.py) exercise truncated ELF files, decoder gaps, altered digests and erroneous held-out outputs. Without CUDA, two optional tool tests are skipped. GitHub Actions runs offline checks.

The six controls expose the complete experimental procedure for seven selected forms. The full catalog, encoding rules and wider research archive remain private.
