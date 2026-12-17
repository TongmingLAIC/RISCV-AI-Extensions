"""P5. Compile a small factorial PTX experiment and independently parse ELF64."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import struct
import subprocess

from .common import need, sha

ROOT = Path(__file__).resolve().parents[1]
PTX = ROOT / "ptx"
# Source controls describe input operations. No SASS opcodes or discovery bit numbers.
CONTROLS = {
    "volta": "sm70",
    "turing": "sm75",
    "ampere_dense": "sm86",
    "ampere_sparse": "sm86",
    "hopper": "sm90a",
    "blackwell": "sm120a",
}
ARCHES = tuple(dict.fromkeys(CONTROLS.values()))
LINE = re.compile(
    r"/\*([0-9a-f]+)\*/\s*([^;\n]+?)\s*;\s*/\* 0x([0-9a-f]{16}) \*/\s*/\* 0x([0-9a-f]{16}) \*/",
    re.I,
)
MMA = re.compile(r"^[A-Z]+MMA\.")


def run(*args):
    return subprocess.run(
        args, capture_output=True, text=True, encoding="utf8", errors="replace", timeout=90
    )


def tool_versions():
    result = {}
    for tool in ("ptxas", "nvdisasm"):
        p = run(tool, "--version")
        need(p.returncode == 0, "Cannot run " + tool)
        result[tool] = p.stdout.strip().splitlines()[-2:]
    return result


def text_section(blob):
    need(blob[:6] == b"\x7fELF\x02\x01" and len(blob) >= 64, "Expected ELF64 little endian")
    start = struct.unpack_from("<Q", blob, 40)[0]
    stride, count, strings = struct.unpack_from("<HHH", blob, 58)
    need(
        stride >= 64 and strings < count and start + stride * count <= len(blob),
        "Broken section table",
    )

    def section(i):
        label, _, _, _, off, length = struct.unpack_from("<IIQQQQ", blob, start + i * stride)
        return label, off, length

    _, base, size = section(strings)
    need(base + size <= len(blob), "Broken name table")
    names = blob[base : base + size]
    parts = []
    for i in range(count):
        label, off, length = section(i)
        if names[label:].split(b"\0", 1)[0] == b".text.tensor_probe":
            need(off + length <= len(blob) and length and length % 16 == 0, "Broken kernel text")
            parts.append((off, blob[off : off + length]))
    need(len(parts) == 1, "Expected one tensor_probe section")
    return parts[0]


def inspect_elf(path):
    blob = path.read_bytes()
    base, text = text_section(blob)
    p = run("nvdisasm", "-c", "-ndf", "-hex", path)
    need(p.returncode == 0, p.stderr[:500])
    need(".text.tensor_probe:" in p.stdout, "Kernel absent from disassembly")
    body = p.stdout.split(".text.tensor_probe:", 1)[1].split("\t.section\t", 1)[0]
    instructions = []
    for addr, s, lo, hi in LINE.findall(body):
        pc = int(addr, 16)
        word = bytes.fromhex(hi + lo)[::-1]
        need(
            pc == len(instructions) * 16 and text[pc : pc + 16] == word,
            f"ELF/nvdisasm mismatch at {pc}",
        )
        instructions.append(dict(pc=pc, offset=base + pc, sass=s.strip(), word=word.hex()))
    need(16 * len(instructions) == len(text), "Incomplete disassembly")
    path.with_suffix(".sass").write_text(body, encoding="utf8")
    return blob, instructions


def compile_one(arch, tag, src, folder):
    path = folder / (tag + ".ptx")
    path.write_bytes(src)
    output = path.with_suffix(".cubin")
    p = run("ptxas", "-arch=sm_" + arch[2:], path, "-o", output)
    if p.returncode:
        message = (p.stderr or p.stdout).strip()
        need(
            p.returncode > 0 and re.search(r"\berror\s*:", message, re.I) and "line " in message,
            f"Compiler failure {tag} {arch}: {message[:250]}",
        )
        path.with_suffix(".log").write_text(message, encoding="utf8")
        return None, []
    return inspect_elf(output)


def census(folder, jobs):
    # Create shared output directories once, before compiler workers start.
    for arch in ARCHES:
        (folder / arch).mkdir(exist_ok=True, parents=True)

    def test(item):
        tag, arch = item
        source = (PTX / (tag + ".ptx")).read_bytes()
        target = b".target sm_" + CONTROLS[tag][2:].encode()
        need(source.count(target) == 1, "Incorrect PTX target")
        src = source.replace(target, b".target sm_" + arch[2:].encode())
        blob, code = compile_one(arch, tag, src, folder / arch)
        matrix = [r for r in code if MMA.match(r["sass"])]
        calls = sum("CALL" in r["sass"] for r in code)
        status = (
            "rejected"
            if blob is None
            else (
                "helper"
                if calls
                else "single" if len(matrix) == 1 else "sequence" if matrix else "no-mma"
            )
        )
        entry = dict(
            tag=tag,
            arch=arch,
            source_sha256=sha(src),
            status=status,
            matrix_count=len(matrix),
            calls=calls,
            opcodes=[
                hex(int.from_bytes(bytes.fromhex(x["word"]), "little") & 4095) for x in matrix
            ],
        )
        if blob is not None:
            entry["elf_sha256"] = sha(blob)
        anchor = None
        if arch == CONTROLS[tag]:
            need(
                matrix and not calls,
                f"Missing direct control {tag}. Use the reference toolchain.",
            )
            anchor = (blob, matrix[0])
        return entry, anchor, {r["sass"].split()[0] for r in matrix}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(test, [(tag, a) for tag in CONTROLS for a in ARCHES]))
    emitted = {a: {} for a in ARCHES}
    for r, _, names in results:
        for name in names:
            emitted[r["arch"]].setdefault(name, set()).add(r["tag"])
    return [r for r, _, _ in results], {r["tag"]: x for r, x, _ in results if x}, emitted


def frame_source(arch):
    """Hold 128 consecutive words live; select the central barrier as the arithmetic slot."""
    src = [
        f".version 8.7\n.target sm_{arch[2:]}\n.address_size 64",
        ".visible .entry tensor_probe(.param .u64 dst,.param .u64 src){",
        ".reg .u64 p,q,i; .reg .u32 x<128>,t; ld.param.u64 p,[src]; ld.param.u64 q,[dst];",
        "mov.u32 t,%tid.x; mul.wide.u32 i,t,512; add.u64 p,p,i; add.u64 q,q,i;",
    ]

    def vec(j):
        return "{" + ",".join("x" + str(i) for i in range(j, j + 4)) + "}"

    src += [f"ld.global.v4.b32 {vec(j)},[p+{j*4}];" for j in range(0, 128, 4)]
    src += ["bar.sync 0;"] * 3
    src += [f"st.global.v4.b32 [q+{j*4}],{vec(j)};" for j in range(0, 128, 4)]
    src.append("ret;}")
    return "\n".join(src).encode()


def build_frame(arch, folder):
    blob, ins = compile_one(arch, "frame", frame_source(arch), folder / arch)
    bars = [i for i, x in enumerate(ins) if x["sass"].startswith("BAR.SYNC")]
    need(len(bars) == 3, "Frame must have three barriers")
    loads, stores = {}, {}
    for i, x in enumerate(ins):
        line = x["sass"]
        if not line.startswith(("LDG.", "STG.")):
            continue
        addr = re.search(r"\[R\d+(?:\.64)?(?:\+(0x[0-9a-f]+))?\]", line)
        load = line.startswith("LDG.")
        need(
            addr and ".128" in line and (i < bars[0] if load else i > bars[-1]),
            "Invalid frame memory operation",
        )
        reg = int(re.search(r" R(\d+)", line)[1])
        for j in range(4):
            (loads if load else stores)[reg + j] = int(addr[1] or "0", 0) // 4 + j
    need(loads == stores == {r: r - 8 for r in range(8, 136)}, "Frame registers changed")
    return blob, ins[bars[1]]
