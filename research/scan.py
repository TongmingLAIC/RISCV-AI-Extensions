"""P6/P7. Decode offline mutations, infer register bit positions and group candidates."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .common import need
from .group import equivalence
from .toolchain import CONTROLS, MMA, run

LINE = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.+?)\s*;\s*$", re.M)
ADDR = re.compile(r"at address 0x([0-9a-fA-F]+)")


def to_int(raw):
    return int.from_bytes(bytes.fromhex(raw), "little")


def to_hex(x):
    return x.to_bytes(16, "little").hex()


def decode_batch(arch, words):
    """Keep the original slot after errors. Never shift later instructions into a hole."""
    result = [None] * len(words)
    pending = list(enumerate(words))
    with TemporaryDirectory() as td:
        path = Path(td) / "batch.bin"
        while pending:
            path.write_bytes(b"".join(w.to_bytes(16, "little") for _, w in pending))
            p = run("nvdisasm", "-b", "SM" + arch[2:], "-raw", path)
            if p.returncode:
                bad = {int(s, 16) for s in ADDR.findall(p.stderr)}
                need(
                    bad and all(pc % 16 == 0 and pc // 16 < len(pending) for pc in bad),
                    f"nvdisasm failed without usable PCs: {p.stderr[:200]}",
                )
                pending = [r for i, r in enumerate(pending) if 16 * i not in bad]
                continue
            seen = set()
            for s, line in LINE.findall(p.stdout):
                pc = int(s, 16)
                need(
                    pc % 16 == 0 and pc // 16 < len(pending) and pc not in seen, "Bad decoder PC"
                )
                seen.add(pc)
                if "INVALID" in line or "???" in line:
                    continue
                result[pending[pc // 16][0]] = " ".join(line.split())
            break
    return result


def parse(s):
    if not s:
        return "", []
    s = re.split(r"\s+[?&]", s, maxsplit=1)[0]
    name, _, body = s.partition(" ")
    return name, [x.strip() for x in body.split(",")]


def change(before, after):
    if not after:
        return "unrendered"
    name, args = parse(before)
    other, rest = parse(after)
    if name != other:
        return "mnemonic" if MMA.match(other) else "other"
    if args == rest:
        return "silent"
    if len(args) == len(rest):
        changed = [i for i, (a, b) in enumerate(zip(args, rest)) if a != b]
        if len(changed) == 1:
            slot = changed[0]
            a, b = [re.fullmatch(r"R(\d+|Z)(\..+)?", x[slot]) for x in (args, rest)]
            if a and b and a[2] == b[2]:
                delta = (255 if a[1] == "Z" else int(a[1])) ^ (255 if b[1] == "Z" else int(b[1]))
                if delta.bit_count() == 1:
                    return f"r{slot}.{delta.bit_length()-1}"
    return "operands"


def fields(effects):
    """Find contiguous register-byte locations from observed changes alone."""
    result = {}
    for i, tag in enumerate(effects):
        m = re.fullmatch(r"r(\d+)\.(\d+)", tag)
        if not m:
            continue
        slot = "r" + m[1]
        pos = i - int(m[2])
        need(result.setdefault(slot, pos) == pos, "Register bit alignment changed")
    for slot, pos in result.items():
        need(
            effects[pos : pos + 8] == [f"{slot}.{i}" for i in range(8)],
            "Incomplete register field " + slot,
        )
    return result


def scan_one(tag, anchor, emitted):
    arch = CONTROLS[tag]
    base = to_int(anchor["word"])
    # Hold all non-opcode bits fixed for one 12-bit sweep per control.
    opwords = [(base & ~4095) | i for i in range(4096)]
    probes = [base] + [base ^ (1 << i) for i in range(128)]
    raw = decode_batch(arch, probes)
    need(raw[0] and parse(raw[0]) == parse(anchor["sass"]), "Seed decode mismatch")
    opcodes = []
    for i in range(0, 4096, 1024):
        opcodes.extend(decode_batch(arch, opwords[i : i + 1024]))
    need(opcodes[base & 4095] == raw[0], "Sweep changed the seed")
    effects = [change(raw[0], s) for s in raw[1:]]
    # Deduplicate identical 128-bit words before grouping by mnemonic and family.
    unique = dict(zip(opwords, opcodes))
    for word, s in zip(probes, raw):
        need(unique.setdefault(word, s) == s, "Inconsistent decode")
    names = Counter(parse(s)[0] for s in unique.values() if s and MMA.match(s))
    families = Counter(n.partition(".")[0] for n in names)
    base_name, base_args = parse(raw[0])
    # Only promote exact public targets, preserving the compiler operand binding.
    # Nothing from the opcode sweep is dispatched to a GPU.
    targets = []
    for i, s in enumerate(raw):
        name, args = parse(s)
        if not name or args != base_args:
            continue
        direct = i == 0 and tag != "blackwell"
        offset = (
            tag == "hopper"
            and ".REGOFFSET." in name
            and name.replace(".REGOFFSET", "") == base_name
        )
        fixed = tag == "blackwell" and name.startswith("MXQMMA.") and ".S2_6.S2_6." in name
        if direct or offset or fixed:
            targets.append(
                dict(
                    name=name,
                    bit=i - 1 if i else None,
                    kind="compiler" if direct else "discovered",
                )
            )
    need(
        len(targets) == (2 if tag == "hopper" else 1),
        "Unexpected number of public candidates " + tag,
    )
    record = dict(
        tag=tag,
        arch=arch,
        seed_le=anchor["word"],
        pc=anchor["pc"],
        offset=anchor["offset"],
        opcode_rendered=sum(bool(x) for x in opcodes),
        opcode_trials=4096,
        unique_words=len(unique),
        matrix_names=len(names),
        families=dict(families),
        effects=effects,
        fields=fields(effects),
        groups=equivalence(unique, parse, emitted, targets),
        targets=targets,
    )
    return record


def scan(anchors, jobs, emitted):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(
            pool.map(lambda tag: scan_one(tag, anchors[tag][1], emitted[CONTROLS[tag]]), CONTROLS)
        )
