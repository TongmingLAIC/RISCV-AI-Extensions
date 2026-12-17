"""Reproduce a bounded five-generation reverse engineering experiment."""

import argparse
import json
from pathlib import Path
import subprocess

from .common import need
from .measure import capture
from .rebuild import derive, validate
from .report import report, verify_inputs, analyze_device
from .toolchain import ROOT


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for cmd, help_text in (
        ("replay", "Recompute the published study from the evidence without CUDA"),
        ("derive", "Use PTX and CUDA binary tools to independently reconstruct the kernels"),
        ("build", "Recompile, scan, rebuild, compare and recover routes using measured data"),
        ("capture", "Measure fresh responses on one compatible Linux GPU"),
    ):
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument("--out", type=Path, help="Output directory (default build/STAGE)")
        if cmd in ("build", "derive"):
            p.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
        if cmd in ("replay", "build"):
            p.add_argument(
                "--traces", type=Path, help="Read a new set of all five measurement files"
            )
        if cmd == "capture":
            p.add_argument("--device", type=int, required=True)
    args = cli.parse_args(argv)
    try:
        out = (args.out or Path("build") / args.stage).resolve()
        protected = ("ptx", "templates", "research", "evidence", "docs", ".git", ".github")
        need(
            out != ROOT and not any(out.is_relative_to(ROOT / d) for d in protected),
            "Choose a separate output folder",
        )
        out.mkdir(parents=True, exist_ok=True)
        if args.stage == "capture":
            path = capture(args.device, out)
            measured = analyze_device(path, out)
            print(path, len(measured), "forms verified with fresh GPU outputs")
            return 0
        if args.stage == "derive":
            data = derive(out, args.jobs)
            print("PTX reconstruction complete.", len(data["kernels"]), "kernels in", out)
            return 0
        verify_inputs()
        if args.stage == "build":
            data = derive(out, args.jobs)
        else:
            data = json.loads((ROOT / "evidence/compiler.json").read_bytes())
        validate(data, out, from_source=args.stage == "build")
        traces = args.traces or ROOT / "evidence/device"
        result = report(data, traces, out)
        print("Compiler evidence:", "local CUDA tools" if args.stage == "build" else "archived")
        print("GPU evidence:", traces, "(no new launches)")
        print(json.dumps(result, indent=2))
        print("Report:", out / "index.html")
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, KeyError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
