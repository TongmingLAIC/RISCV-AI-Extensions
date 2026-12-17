"""Recover machine words and their ELF carriers from the compiler experiment.

The reconstruction path deliberately consumes neither the release catalog nor the
shipped ELF templates. They are used only as a subsequent independent cross-check.
"""

from pathlib import Path
import csv, json
from .common import need, sha
from .toolchain import (
    ROOT,
    PTX,
    ARCHES,
    CONTROLS,
    build_frame,
    census,
    inspect_elf,
    tool_versions,
    MMA,
)
from .scan import scan, fields, to_int, to_hex


def write_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def derive_word(probe, target, custom=False):
    """Apply the discovered mutation, then rebind ordinary warp operands to the frame ABI."""
    word = to_int(probe["seed_le"])
    if target["bit"] is not None:
        bit = target["bit"]
        need(
            0 <= bit < 128 and probe["effects"][bit] == "mnemonic", "No such mnemonic transition"
        )
        word ^= 1 << bit
    arch = probe["arch"]
    if arch == "sm90a" or (arch == "sm120a" and not custom):
        return bytes.fromhex(to_hex(word))
    # The frame is a harness design decision. Replace scheduling, remove reuse flags,
    # wait for all input loads and allow 15 cycles before the following barrier.
    ctrl = (63 << 11) | (63 << 5) | 15
    word = (word & ((1 << 105) - 1)) | (ctrl << 105)
    binding = [8, 12, 16, 20, 24, 28] if custom else [8, 24, 40, 56]
    if probe["tag"] == "ampere_sparse":
        binding.append(72)
    positions = fields(probe["effects"])
    need(set(positions) == {f"r{i}" for i in range(len(binding))}, "Missing register fields")
    for i, new in enumerate(binding):
        shift = positions[f"r{i}"]
        word = (word & ~(255 << shift)) | (new << shift)
    return word.to_bytes(16, "little")


def variants(probes):
    for p in probes:
        for t in p["targets"]:
            yield p, t, False
            if p["arch"] == "sm120a":
                yield p, t, True


def template_name(probe, custom):
    arch = probe["arch"]
    kind = "probe" if arch in ("sm90a", "sm120a") and not custom else "frame"
    return arch + "-" + kind


def write_kernel(out, template, probe, target, custom, compare=False):
    path = out / "kernels"
    path.mkdir(exist_ok=True, parents=True)
    base, slot = template
    name = target["name"]
    word = derive_word(probe, target, custom)
    pos = slot["offset"]
    need(base[pos : pos + 16] == bytes(16), "Expected a zero slot")
    blob = base[:pos] + word + base[pos + 16 :]
    stem = probe["arch"] + "-" + name + ("-custom" if custom else "")
    binary = path / (stem + ".bin")
    obj = path / (stem + ".cubin")
    if compare:
        need(binary.read_bytes() == word and obj.read_bytes() == blob, "Derived bytes changed")
    else:
        binary.write_bytes(word)
        obj.write_bytes(blob)
    return obj, dict(
        arch=probe["arch"],
        tag=probe["tag"],
        name=name,
        custom=custom,
        origin=target["kind"],
        bit=target["bit"],
        pc=slot["pc"],
        offset=pos,
        word_le=word.hex(),
        sha256=sha(blob),
    )


def derive(out, jobs):
    """Generate control cubins, discover candidates and build seven default forms + one binding."""
    versions = tool_versions()
    matrix, anchors, emitted = census(out / "compiler", jobs)
    probes = scan(anchors, jobs, emitted)
    templates = {}
    for a in ARCHES:
        if a != "sm90a":
            templates[a + "-frame"] = build_frame(a, out / "compiler")
    for tag in ("hopper", "blackwell"):
        templates[CONTROLS[tag] + "-probe"] = anchors[tag]
    dest = out / "templates"
    dest.mkdir(exist_ok=True, parents=True)
    refs = {}
    for key, (blob, slot) in templates.items():
        off = slot["offset"]
        empty = blob[:off] + bytes(16) + blob[off + 16 :]
        (dest / (key + ".elf.in")).write_bytes(empty)
        refs[key] = dict(sha256=sha(empty), offset=off, pc=slot["pc"])
        templates[key] = (empty, slot)
    kernels = []
    for probe, target, custom in variants(probes):
        obj, rec = write_kernel(
            out, templates[template_name(probe, custom)], probe, target, custom
        )
        blob, ins = inspect_elf(obj)
        ops = [x for x in ins if MMA.match(x["sass"])]
        need(
            len(ops) == 1
            and ops[0]["sass"].split()[0] == target["name"]
            and ops[0]["word"] == rec["word_le"]
            and ops[0]["pc"] == rec["pc"],
            "Derived kernel failed disassembly",
        )
        kernels.append(rec)
    result = dict(
        schema=1, tools=versions, census=matrix, scans=probes, templates=refs, kernels=kernels
    )
    write_json(out / "compiler.json", result)
    tables(out, result)
    return result


def tables(out, result):
    for name, key in [("families", "groups"), ("candidates", "targets")]:
        write_csv(
            out / (name + ".csv"),
            [
                dict(arch=p["arch"], control=p["tag"], **item)
                for p in result["scans"]
                for item in p[key]
            ],
        )
    write_csv(
        out / "fields.csv",
        [
            dict(arch=p["arch"], control=p["tag"], operand=key, low=pos, high=pos + 7)
            for p in result["scans"]
            for key, pos in p["fields"].items()
        ],
    )
    write_csv(out / "census.csv", result["census"])
    write_csv(out / "kernels.csv", result["kernels"])
    write_csv(
        out / "bits.csv",
        [
            dict(arch=p["arch"], control=p["tag"], bit=i, effect=effect)
            for p in result["scans"]
            for i, effect in enumerate(p["effects"])
        ],
    )


def validate(result, out, from_source=False):
    """Require agreement with the independent public encoder and recorded device hashes."""
    from tensor_asm import Assembler

    asm = Assembler()
    need(result["schema"] == 1, "Result schema")
    census_rows = result["census"]
    need(
        [(r["tag"], r["arch"]) for r in census_rows]
        == [(k, a) for k in CONTROLS for a in ARCHES],
        "Census shape",
    )
    for r in census_rows:
        name = r["tag"]
        src = (
            (PTX / (name + ".ptx"))
            .read_bytes()
            .replace(
                b".target sm_" + CONTROLS[name][2:].encode(),
                b".target sm_" + r["arch"][2:].encode(),
            )
        )
        need(sha(src) == r["source_sha256"], "PTX changed " + name)
    need(result["templates"].keys() == asm.templates.keys(), "Template set changed")
    templates = {}
    for key, spec in result["templates"].items():
        base = (ROOT / "templates" / (key + ".elf.in")).read_bytes()
        ref = asm.templates[key]
        need(
            spec == {k: ref[k] for k in ("sha256", "offset", "pc")}
            and sha(base) == spec["sha256"],
            f"Template {key} differs from CUDA 12.8 evidence. Keep local results separate.",
        )
        templates[key] = (base, spec)
    need([p["tag"] for p in result["scans"]] == list(CONTROLS), "Missing scan")
    for p in result["scans"]:
        need(
            p["arch"] == CONTROLS[p["tag"]]
            and len(p["effects"]) == 128
            and p["opcode_trials"] == 4096
            and p["unique_words"] == 4096 + 116,
            "Incomplete scan",
        )
        need(fields(p["effects"]) == p["fields"], "Register evidence changed")
        need(
            {g["family"]: g["mnemonics"] for g in p["groups"]} == p["families"],
            "Family totals changed",
        )
        need(sum(p["families"].values()) == p["matrix_names"], "Mnemonic totals changed")
        for target in p["targets"]:
            need(
                bool(target["compiler_controls"]) == (target["bit"] is None),
                "Inconsistent candidate evidence",
            )
    expected = {(r["arch"], r["name"], False) for r in asm.rows}
    expected.add(("sm120a", asm.check["instruction"].split()[0], True))
    observed = []
    for probe, target, custom in variants(result["scans"]):
        key = template_name(probe, custom)
        obj, rec = write_kernel(out, templates[key], probe, target, custom, compare=from_source)
        text = asm.check["instruction"] if custom else target["name"]
        official, info = asm.generate(probe["arch"], text, cubin=True)
        need(
            info["hardware_match"] and official == obj.read_bytes(),
            "Public encoder mismatch " + text,
        )
        observed.append(rec)
    need(
        len(observed) == len(expected)
        and {(r["arch"], r["name"], r["custom"]) for r in observed} == expected,
        "Unexpected reconstructed forms",
    )
    need(observed == result["kernels"], "Reference hashes or words changed")
    tables(out, result)
