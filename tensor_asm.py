"""Build one of seven public Tensor Core SASS examples as a word or a CUDA cubin."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
CATALOG_SHA256 = "508a264fbc76faf975a12e1e4c4ca4b9a7be5ffa6988ba65c8561802ce561fbd"
CHECK_SHA256 = "6bc575c2e105f0b3fe03545c5ba8d0f44e4f97b2fa38a2a96c273345b8f5edc8"
FIELDS = ("shape", "input", "acc", "sparse", "metadata", "scale")
ALIASES = {
    "fp16": "f16",
    "fp32": "f32",
    "int8": "s8",
    "int32": "s32",
    "q2.6": "s2_6",
    "ue8m0": "e8",
}


def need(test, message):
    if not test:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def arch_key(arch):
    a = arch.lower().replace("_", "").removeprefix("sm")
    return "sm" + {"90": "90a", "120": "120a"}.get(a, a)


def operands(text):
    tokens = [x.strip().upper() for x in text.split(",")]
    need(all(tokens), "Empty operand")
    return tokens


def encode(row, args, custom, as_kernel):
    """Assemble a word using only the selected example's function and operand fields."""
    arch = row["arch"]
    ctrl = int(row["control"], 16)
    if custom and arch == "sm120a":
        # Different bindings need the 32-lane register-window kernel.
        ctrl = 0x1FFEF
    word = int(row["opcode"], 16) | (7 << 12) | int(row["function"], 16) | (ctrl << 105)
    if arch == "sm90a":
        # Both Hopper examples use the same fixed shared-memory descriptors and metadata.
        need(not custom, "The public Hopper pair uses fixed operands. See --list.")
        d, desc, c, pred, e, sel, bar = args
        need((pred, sel, bar) == ("!UP0", "0X0", "GSB0"), "Invalid Hopper configuration")
        ur = int(re.fullmatch(r"GDESC\[UR(\d+)\]", desc)[1])
        word |= (int(d[1:]) << 16) | (ur << 24) | (int(e[1:]) << 40) | (int(c[1:]) << 64)
        word |= (7 << 87) | (1 << 90) | (1 << 91)
        return word.to_bytes(16, "little")

    sparse = row["operation"]["sparse"]
    scaled = arch == "sm120a"
    need(len(args) == 4 + 2 * sparse + 3 * scaled, "Expected operands like " + row["operands"])
    window = as_kernel and (row["template"].endswith("-frame") or custom)

    def register(index, width=1):
        token = args[index]
        layout = ""
        if arch in ("sm70", "sm75") and index in (1, 2):
            layout = ".ROW" if index == 1 else ".COL"
            token = token.removesuffix(layout)
        need(
            re.fullmatch(r"R(?:0|[1-9]\d{0,2})", token),
            "Invalid register or layout " + args[index],
        )
        n = int(token[1:])
        need(n + width <= 255 and n % width == 0, "Misaligned or invalid register group " + token)
        if window:
            need(
                8 <= n and n + width <= 136,
                "Register group must fit R8..R135 in the frame kernel",
            )
        args[index] = token + layout
        return n

    for i, shift in enumerate((16, 24, 32, 64)):
        word |= register(i, row["widths"][i]) << shift
    if arch == "sm70":
        word |= 1 << 74  # B is column-major in the selected STEP0 form.
    if sparse:
        need(args[5] in ("0", "0X0"), "The public sparse example uses selector 0")
        args[5] = "0X0"
        word |= register(4) << 40
    if scaled:
        need(args[6] == "URZ", "The scale example uses URZ")
        word |= (register(4) << 40) | (register(5) << 52) | (7 << 60) | (31 << 73)
    return word.to_bytes(16, "little")


class Assembler:
    """Select from the public examples, then build a word or a standalone probe kernel."""

    def __init__(self):
        data = (ROOT / "examples.json").read_bytes()
        need(
            sha(data) == CATALOG_SHA256,
            "Unexpected examples.json. Restore the release file with LF line endings.",
        )
        db = json.loads(data)
        self.rows = db["examples"]
        self.templates = db["templates"]
        record = (ROOT / "blackwell_check.json").read_bytes()
        need(sha(record) == CHECK_SHA256, "Unexpected blackwell_check.json")
        self.check = json.loads(record)

    def find(self, arch=None, **filters):
        need(filters.keys() <= set(FIELDS), "Unsupported operation filter")
        query = {}
        for key, val in filters.items():
            if isinstance(val, str):
                val = val.lower()
                if key in ("input", "acc", "scale"):
                    val = ALIASES.get(val, val)
            query[key] = val
        for row in self.rows:
            if arch and arch_key(arch) != row["arch"]:
                continue
            if all(row["operation"].get(k) == v for k, v in query.items()):
                yield row

    def select(self, arch, **filters):
        need(
            arch and filters, "Specify --arch and a filter such as --input, or use --instruction"
        )
        matches = list(self.find(arch, **filters))
        need(matches, "No public example matches. Try --list.")
        if len(matches) > 1:
            hint = (
                "--dense or --sparse"
                if arch_key(arch) == "sm86"
                else "--metadata standard or --metadata regoffset"
            )
            raise ValueError("Multiple examples. Specify " + hint)
        return matches[0]

    def generate(self, arch, instruction, *, cubin=False):
        parts = instruction.strip().removesuffix(";").split(None, 1)
        need(arch and parts, "An architecture and instruction are required")
        row = next((x for x in self.find(arch) if x["name"].upper() == parts[0].upper()), None)
        need(row is not None, "Instruction outside the seven public examples. See --list.")
        default = operands(row["operands"])
        args = operands(parts[1]) if len(parts) > 1 else default.copy()
        custom = args != default
        data = word = encode(row, args, custom, cubin)
        arch = row["arch"]
        result = dict(
            arch=arch,
            name=row["name"],
            operation=row["operation"],
            assembly=row["name"] + " " + ", ".join(args),
            word_le=word.hex(),
            word128="0x" + word[::-1].hex(),
            format="cubin" if cubin else "bin",
            hardware_match=None,
        )
        if cubin:
            key = "sm120a-frame" if custom and arch == "sm120a" else row["template"]
            t = self.templates[key]
            base = (ROOT / "templates" / (key + ".elf.in")).read_bytes()
            pos = t["offset"]
            need(
                sha(base) == t["sha256"] and base[pos : pos + 16] == bytes(16),
                "Invalid template " + key,
            )
            data = base[:pos] + word + base[pos + 16 :]
            digest = sha(data)
            if not custom:
                need(digest == row["hardware_sha256"], "Default kernel checksum mismatch")
            if digest == row["hardware_sha256"]:
                result["hardware_match"] = "default"
            elif digest == self.check["cubin_sha256"]:
                result["hardware_match"] = "blackwell_check"
            result.update(
                template=key,
                pc=t["pc"],
                offset=pos,
                abi=dict(t["abi"], entry="tensor_probe", params=["dst", "src"], grid_x=1),
            )
        result.update(sha256=sha(data), size=len(data))
        return data, result


def verify(data, report):
    """Disassemble the generated artifact without loading it on a GPU."""
    cubin = report["format"] == "cubin"
    need(sha(data) == report["sha256"], "Artifact checksum mismatch")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / ("probe.cubin" if cubin else "word.bin")
        path.write_bytes(data)
        options = ["-c", "-ndf", "-hex"] if cubin else ["-b", "SM" + report["arch"][2:], "-raw"]
        run = subprocess.run(
            ["nvdisasm", *options, str(path)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        )
    need(run.returncode == 0, run.stderr[:500] or "nvdisasm failed")
    pc = report.get("pc", 0)
    pattern = rf"/\*0*{pc:x}\*/\s*([^;\n]+?)\s*;"
    if cubin:
        pattern += r"\s*/\* 0x([0-9a-f]{16}) \*/\s*/\* 0x([0-9a-f]{16}) \*/"
    found = re.search(pattern, run.stdout, re.I)
    need(found is not None, "Missing instruction at target PC")
    if cubin:
        need(
            bytes.fromhex(found[3] + found[2])[::-1].hex() == report["word_le"],
            "Wrong bytes at target PC",
        )
    actual = re.split(r"\s+[?&]", found[1].strip(), maxsplit=1)[0]

    def compact(s):
        return "".join(s.upper().split())

    need(compact(actual) == compact(report["assembly"]), "Unexpected disassembly " + actual)
    return actual


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("-a", "--arch", help="sm70, sm75, sm86, sm90a or sm120a")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("-i", "--instruction", help="Public SASS name and optional operands")
    mode.add_argument(
        "--list", action="store_true", help="List public examples, optionally filtered"
    )
    p.add_argument("--shape", help="MxNxK instruction tile")
    p.add_argument("--input", help="fp16, int8 or q2.6")
    p.add_argument("--acc", help="fp32 or int32")
    p.add_argument("--scale", help="none or e8")
    p.add_argument("--metadata", choices=["standard", "regoffset"])
    sparse = p.add_mutually_exclusive_group()
    sparse.add_argument("--sparse", action="store_true", default=None)
    sparse.add_argument("--dense", dest="sparse", action="store_false", default=None)
    p.add_argument("--operands", help="Override warp registers when selecting by operation")
    p.add_argument("-o", "--output", type=Path, help="New .bin, .cubin, .hex or .json file")
    p.add_argument(
        "--verify", action="store_true", help="Check the generated bytes using nvdisasm"
    )
    p.add_argument("--json", action="store_true", help="Print JSON metadata")
    opt = p.parse_args(argv)
    try:
        asm = Assembler()
        filters = {k: getattr(opt, k) for k in FIELDS if getattr(opt, k) is not None}
        if opt.list:
            need(
                opt.output is None and opt.operands is None and not opt.verify,
                "--list accepts filters only",
            )
            rows = list(asm.find(opt.arch, **filters))
            need(rows, "No matching public examples")
            if opt.json:
                print(json.dumps(rows, indent=2))
            else:
                for r in rows:
                    print(r["arch"], r["name"], r["operands"])
            return 0
        need(opt.arch, "Specify --arch")
        if opt.instruction is not None:
            need(
                not filters and opt.operands is None,
                "Use either --instruction or operation filters",
            )
            text = opt.instruction
        else:
            text = asm.select(opt.arch, **filters)["name"]
            if opt.operands is not None:
                need(opt.operands.strip().rstrip(";").strip(), "Empty operands")
                text += " " + opt.operands
        ext = opt.output.suffix.lower() if opt.output else ".bin"
        need(ext in (".bin", ".cubin", ".hex", ".json"), "Expected .bin, .cubin, .hex or .json")
        data, report = asm.generate(opt.arch, text, cubin=ext == ".cubin")
        if opt.verify:
            report["nvdisasm"] = verify(data, report)
        if opt.output:
            payload = data
            if ext == ".hex":
                payload = (report["word128"] + "\n").encode()
            if ext == ".json":
                payload = (json.dumps(report, indent=2) + "\n").encode()
            with opt.output.open("xb") as f:
                f.write(payload)
        if opt.json:
            print(json.dumps(report, indent=2))
        else:
            print(report["arch"], report["assembly"])
            print("128-bit", report["word128"])
            print("LE     ", report["word_le"])
            if opt.verify:
                print("nvdisasm OK")
            if opt.output:
                print("Wrote", opt.output)
            if ext == ".cubin":
                print("Hardware record", report["hardware_match"] or "none")
                print("ABI", json.dumps(report["abi"]))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
