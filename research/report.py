"""Join compiler evidence, exact kernel fingerprints and measured operand routes."""

import json
from collections import Counter
from pathlib import Path

from .common import need, sha
from .infer import recover
from .measure import read
from .rebuild import write_csv, write_json
from .toolchain import ROOT, ARCHES, CONTROLS


def verify_inputs():
    manifest = json.loads((ROOT / "evidence/sha256.json").read_bytes())
    expected = {
        "examples.json",
        "gpu_results.json",
        "blackwell_check.json",
        "evidence/compiler.json",
    }
    expected.update(f"ptx/{tag}.ptx" for tag in CONTROLS)
    expected.update(f"evidence/device/{a}.json.gz" for a in ARCHES)
    expected.update(
        f"templates/{t}.elf.in"
        for t in json.loads((ROOT / "examples.json").read_bytes())["templates"]
    )
    need(set(manifest) == expected, "Incomplete evidence manifest")
    for name, digest in manifest.items():
        path = (ROOT / name).resolve()
        need(
            ROOT in path.parents and sha(path.read_bytes()) == digest,
            "Changed experiment input " + name,
        )


def analyze_device(path, out):
    records = []
    for exp, table in read(path):
        routes, metrics = recover(exp, table)
        item = dict(**metrics, lanes=exp.lanes, per_lane=exp.nd, routes=routes)
        key = exp.arch + "-" + exp.name
        write_json(out / "routes" / (key + ".json"), item)
        records.append(item)
    return records


def compare_hopper(items):
    # Infer the metadata permutation from paired output routes, without a formula.
    a, b = sorted(
        [x for x in items if x["arch"] == "sm90a"], key=lambda x: ".REGOFFSET." in x["name"]
    )
    need(len(a["routes"]) == len(b["routes"]) == 512, "Hopper output count")
    perm = {}
    for r, s in zip(a["routes"], b["routes"]):
        need(
            r["c"] == s["c"] and len(r["groups"]) == len(s["groups"]) == 8, "Accumulator mismatch"
        )
        for u, v in zip(r["groups"], s["groups"]):
            need(u[:3] == v[:3], "Different operand pairs")
            need(perm.setdefault(u[3], v[3]) == v[3], "Conflicting metadata routes")
    need(len(perm) == len(set(perm.values())) == 512, "Not a metadata bijection")
    return [dict(standard=k, regoffset=perm[k]) for k in sorted(perm)]


def summary(matrix, items):
    outputs = sum(r["outputs"] for r in items)
    tests = sum(t["outputs"] for r in items for t in r["holdouts"])
    probes = sum(r["probes"] for r in items)
    return dict(
        census=dict(Counter(r["status"] for r in matrix["census"])),
        opcode_trials=sum(r["opcode_trials"] for r in matrix["scans"]),
        bit_trials=sum(len(r["effects"]) for r in matrix["scans"]),
        distinct_control_word_pairs=sum(r["unique_words"] for r in matrix["scans"]),
        forms=len(items),
        kernels=len(matrix["kernels"]),
        routes=outputs,
        probes=probes,
        holdout_launches=sum(len(r["holdouts"]) for r in items),
        holdout_components=tests,
        errors=sum(t["errors"] for r in items for t in r["holdouts"]),
    )


def markdown(matrix, items, stats):
    lines = [
        "# Tensor Core SASS · public experiment results",
        "",
        "This report covers the seven public forms. The compiler matrix uses six PTX controls on five targets. Device analysis uses recorded GPU outputs.",
        "",
        "## P5 · compiler matrix",
        "",
        "Each cell describes this PTX input and toolchain. A rejection is a compiler observation. A helper contains a call. A sequence contains several matrix instructions.",
        "",
        "| Control | " + " | ".join(ARCHES) + " |",
        "|---|" + "---|" * len(ARCHES),
    ]
    for tag in CONTROLS:
        lines.append(
            "| "
            + tag
            + " | "
            + " | ".join(r["status"] for r in matrix["census"] if r["tag"] == tag)
            + " |"
        )
    lines += [
        "",
        "## P6 · offline scan and candidate selection",
        "",
        f"The six controls contributed {stats['opcode_trials']:,} opcode trials and {stats['bit_trials']:,} one-bit trials. The low 12 bit flips overlap the opcode sweep. Counts below are per control. Other decoded forms are excluded from the public catalog.",
        "",
        "| Control | Decoded opcode trials | Distinct matrix names | Public targets |",
        "|---|---:|---:|---|",
    ]
    for r in matrix["scans"]:
        targets = ", ".join(
            x["name"] + (" (bit " + str(x["bit"]) + ")" if x["bit"] is not None else "")
            for x in r["targets"]
        )
        lines.append(
            f"| {r['tag']} | {r['opcode_rendered']} / 4096 | {r['matrix_names']} | {targets} |"
        )
    lines += [
        "",
        "## P7 · grouping evidence",
        "",
        "Each control is grouped separately. An operand class shares a mnemonic and printed operands. A compiler hit means at least one of the six PTX bodies emitted that mnemonic in the target entry point. Hardware evidence applies only to the tested bindings.",
        "",
        "| Target | Public name | Unique words | Operand classes | PTX control hits |",
        "|---|---|---:|---:|---|",
    ]
    for p in matrix["scans"]:
        for t in p["targets"]:
            hits = ", ".join(t["compiler_controls"]) or "none"
            lines.append(
                f"| {p['arch']} | {t['name']} | {t['words']} | {t['operand_classes']} | {hits} |"
            )
    lines += [
        "",
        "## P8 · measured dataflow",
        "",
        "A route describes one output component. The model infers the accumulator, multiplicand pairs, metadata and scale indices before evaluating three held-out inputs per form.",
        "",
        "| Target | Instruction | Probes | Routes | Held-out components | Errors |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in items:
        count = sum(t["outputs"] for t in r["holdouts"])
        errors = sum(t["errors"] for t in r["holdouts"])
        lines.append(
            f"| {r['arch']} | {r['name']} | {r['probes']} | {r['outputs']} | {count} | {errors} |"
        )
    lines += [
        "",
        f"Across {stats['probes']:,} probes, the experiment recovered {stats['routes']:,} output routes. The {stats['holdout_launches']} held-out launches produced {stats['holdout_components']:,} components with {stats['errors']} mismatches.",
        "",
        "## P8.5 · reconstruction",
        "",
        f"All {stats['kernels']} kernels, including the extra register binding, matched the public assembler and recorded cubin hashes. New hardware execution requires an explicit device command. Results apply to the published shapes, layouts and test values.",
        "",
    ]
    return "\n".join(lines)


def report(matrix, traces, out):
    items = []
    for arch in ARCHES:
        items.extend(analyze_device(traces / (arch + ".json.gz"), out))
    perm = compare_hopper(items)
    write_csv(out / "hopper_metadata.csv", perm)
    stats = summary(matrix, items)
    write_json(out / "summary.json", stats)
    write_csv(
        out / "holdouts.csv",
        [dict(arch=x["arch"], name=x["name"], **test) for x in items for test in x["holdouts"]],
    )
    (out / "REPORT.md").write_bytes(markdown(matrix, items, stats).encode())
    payload = dict(stats=stats, items=items, scans=matrix["scans"], matrix=matrix["census"])
    text = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    html = Path(__file__).with_name("view.html").read_text(encoding="utf8")
    (out / "index.html").write_bytes(html.replace("__PUBLIC_DATA__", text).encode())
    return stats
