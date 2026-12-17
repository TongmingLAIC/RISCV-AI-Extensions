# Tensor Core SASS · public experiment results

This report covers the seven public forms. The compiler matrix uses six PTX controls on five targets. Device analysis uses recorded GPU outputs.

## P5 · compiler matrix

Each cell describes this PTX input and toolchain. A rejection is a compiler observation. A helper contains a call. A sequence contains several matrix instructions.

| Control | sm70 | sm75 | sm86 | sm90a | sm120a |
|---|---|---|---|---|---|
| volta | sequence | sequence | helper | helper | helper |
| turing | rejected | single | single | single | single |
| ampere_dense | rejected | rejected | single | single | single |
| ampere_sparse | rejected | rejected | single | single | helper |
| hopper | rejected | rejected | rejected | single | rejected |
| blackwell | rejected | rejected | rejected | rejected | single |

## P6 · offline scan and candidate selection

The six controls contributed 24,576 opcode trials and 768 one-bit trials. The low 12 bit flips overlap the opcode sweep. Counts below are per control. Other decoded forms are excluded from the public catalog.

| Control | Decoded opcode trials | Distinct matrix names | Public targets |
|---|---:|---:|---|
| volta | 120 / 4096 | 6 | HMMA.884.F32.F32.STEP0 |
| turing | 199 / 4096 | 6 | IMMA.8816.S8.S8 |
| ampere_dense | 275 / 4096 | 6 | HMMA.16816.F32 |
| ampere_sparse | 266 / 4096 | 7 | HMMA.SP.16816.F32 |
| hopper | 227 / 4096 | 11 | HGMMA.SP.64x8x32.F32, HGMMA.SP.REGOFFSET.64x8x32.F32 (bit 74) |
| blackwell | 170 / 4096 | 9 | MXQMMA.SF.16832.F32.S2_6.S2_6.E8 (bit 2) |

## P7 · grouping evidence

Each control is grouped separately. An operand class shares a mnemonic and printed operands. A compiler hit means at least one of the six PTX bodies emitted that mnemonic in the target entry point. Hardware evidence applies only to the tested bindings.

| Target | Public name | Unique words | Operand classes | PTX control hits |
|---|---|---:|---:|---|
| sm70 | HMMA.884.F32.F32.STEP0 | 106 | 41 | volta |
| sm75 | IMMA.8816.S8.S8 | 100 | 36 | turing |
| sm86 | HMMA.16816.F32 | 104 | 41 | ampere_dense |
| sm86 | HMMA.SP.16816.F32 | 103 | 52 | ampere_sparse |
| sm90a | HGMMA.SP.64x8x32.F32 | 92 | 42 | hopper |
| sm90a | HGMMA.SP.REGOFFSET.64x8x32.F32 | 1 | 1 | none |
| sm120a | MXQMMA.SF.16832.F32.S2_6.S2_6.E8 | 1 | 1 | none |

## P8 · measured dataflow

A route describes one output component. The model infers the accumulator, multiplicand pairs, metadata and scale indices before evaluating three held-out inputs per form.

| Target | Instruction | Probes | Routes | Held-out components | Errors |
|---|---|---:|---:|---:|---:|
| sm70 | HMMA.884.F32.F32.STEP0 | 257 | 64 | 192 | 0 |
| sm75 | IMMA.8816.S8.S8 | 257 | 64 | 192 | 0 |
| sm86 | HMMA.16816.F32 | 257 | 128 | 384 | 0 |
| sm86 | HMMA.SP.16816.F32 | 1025 | 128 | 384 | 0 |
| sm90a | HGMMA.SP.64x8x32.F32 | 1665 | 512 | 1536 | 0 |
| sm90a | HGMMA.SP.REGOFFSET.64x8x32.F32 | 1665 | 512 | 1536 | 0 |
| sm120a | MXQMMA.SF.16832.F32.S2_6.S2_6.E8 | 527 | 128 | 384 | 0 |

Across 5,653 probes, the experiment recovered 1,536 output routes. The 21 held-out launches produced 4,608 components with 0 mismatches.

## P8.5 · reconstruction

All 8 kernels, including the extra register binding, matched the public assembler and recorded cubin hashes. New hardware execution requires an explicit device command. Results apply to the published shapes, layouts and test values.
