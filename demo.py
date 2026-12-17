"""Two reproducible checks on published samples. No CUDA installation is required."""

import struct

from tensor_asm import Assembler, need, sha


def hopper(asm):
    """Locate the bit that distinguishes two metadata bindings in one H100 probe."""
    pairs = []
    for metadata in ("standard", "regoffset"):
        row = asm.select("sm90a", metadata=metadata)
        pairs.append(asm.generate("sm90a", row["name"], cubin=True))
    (a, ra), (b, rb) = pairs
    need(ra["offset"] == rb["offset"] and len(a) == len(b), "Different kernel layouts")
    diff = [(i, x ^ y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    need(len(diff) == 1, "Expected one changed byte")
    index, mask = diff[0]
    need(mask.bit_count() == 1, "Expected a single changed bit")
    bit = 8 * (index - ra["offset"]) + mask.bit_length() - 1
    need(bit == 74, "Unexpected bit position")
    return bit


def blackwell(asm):
    """Rebuild the input and expected result of a recorded 32-thread computation."""
    record = asm.check
    blob, info = asm.generate(record["arch"], record["instruction"], cubin=True)
    need(sha(blob) == record["cubin_sha256"], "Different cubin")
    need(info["template"] == "sm120a-frame", "Unexpected ABI")
    # In the frame ABI register Rr starts at byte 4*(r-8) in each lane.
    lane = bytearray(512)
    lane[16:48] = b"\x40" * 32  # A and B fragments with signed Q2.6 values of +1
    lane[48:64] = struct.pack("<4f", 3, 3, 3, 3)
    lane[64:96] = b"\x7f" * 32  # Unit scale bytes
    src = bytes(lane) * 32
    value = 32 * (64 / 64) ** 2 + 3
    lane[0:16] = struct.pack("<4f", *([value] * 4))
    expected = bytes(lane) * 32
    need(sha(src) == record["input_sha256"], "Different input buffer")
    need(sha(expected) == record["output_sha256"], "Expected output differs from hardware digest")
    return value


if __name__ == "__main__":
    assembler = Assembler()
    print(f"H100 pair differs only at instruction bit {hopper(assembler)}.")
    print(f"RTX 6000D recorded hashes match. All 128 FP32 results equal {blackwell(assembler)}.")
    print("Offline comparison only. No GPU kernel was launched.")
