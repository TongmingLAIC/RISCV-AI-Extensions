"""Regression and negative tests for the public reverse engineering workflow."""

import csv
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.infer import recover
from research.measure import read
from research.rebuild import derive_word, validate
from research.report import report, verify_inputs
from research.scan import decode_batch, fields
from research.toolchain import ROOT, text_section, tool_versions


EVIDENCE = ROOT / "evidence"


def matrix():
    return json.loads((EVIDENCE / "compiler.json").read_bytes())


class Research(unittest.TestCase):
    def test_replay_all_five(self):
        verify_inputs()
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            data = matrix()
            validate(data, out)
            stats = report(data, EVIDENCE / "device", out)
            self.assertEqual(stats["census"], dict(single=11, sequence=2, helper=4, rejected=13))
            self.assertEqual(
                (
                    stats["opcode_trials"],
                    stats["bit_trials"],
                    stats["distinct_control_word_pairs"],
                ),
                (24576, 768, 25272),
            )
            self.assertEqual(
                (stats["forms"], stats["kernels"], stats["probes"], stats["routes"]),
                (7, 8, 5653, 1536),
            )
            self.assertEqual(
                (stats["holdout_launches"], stats["holdout_components"], stats["errors"]),
                (21, 4608, 0),
            )
            self.assertNotIn("__PUBLIC_DATA__", (out / "index.html").read_text(encoding="utf8"))
            ranks = list(csv.DictReader((out / "hopper_metadata.csv").read_text().splitlines()))
            self.assertEqual(len(ranks), 512)
            self.assertEqual(ranks[1], dict(standard="1", regoffset="8"))
            self.assertEqual(len({r["regoffset"] for r in ranks}), 512)
            routes = {p.stem: json.loads(p.read_bytes()) for p in (out / "routes").glob("*.json")}

            def one(prefix):
                return next(v for k, v in routes.items() if k.startswith(prefix))

            sparse = one("sm86-HMMA.SP")
            hopper = one("sm90a-")
            self.assertEqual(sparse["routes"][0]["groups"][0][2], [0, 1, 4, 5])
            self.assertEqual(hopper["routes"][0]["groups"][0][2], [0, 1, 2, 3])
            self.assertEqual((sparse["metadata_indices"], hopper["metadata_indices"]), (64, 512))
            self.assertEqual((one("sm120a")["scale_a"], one("sm120a")["scale_b"]), (16, 8))

    def test_discovery_evidence(self):
        data = matrix()
        targets = [
            (p["arch"], t["bit"])
            for p in data["scans"]
            for t in p["targets"]
            if not t["compiler_controls"]
        ]
        self.assertEqual(targets, [("sm90a", 74), ("sm120a", 2)])
        p = data["scans"][-1]
        self.assertEqual(fields(p["effects"])["r5"], 52)
        p["effects"][2] = "silent"
        with self.assertRaisesRegex(ValueError, "transition"):
            derive_word(p, p["targets"][0])
        p["effects"][52] = "silent"
        with self.assertRaisesRegex(ValueError, "Incomplete register"):
            fields(p["effects"])

    def test_decoder_hole_preserves_indices(self):
        fail = subprocess.CompletedProcess([], 1, "", "error at address 0x10")
        ok = subprocess.CompletedProcess([], 0, "/*0000*/ A ;\n/*0010*/ B ;\n", "")
        with patch("research.scan.run", side_effect=[fail, ok]):
            self.assertEqual(decode_batch("sm70", [0, 1, 2]), ["A", None, "B"])

    def test_elf_rejects_truncation(self):
        blob = (ROOT / "templates/sm70-frame.elf.in").read_bytes()
        off, section = text_section(blob)
        self.assertEqual(blob[off : off + len(section)], section)
        with self.assertRaises(ValueError):
            text_section(blob[:64])

    def test_digest_and_corrupt_output(self):
        path = EVIDENCE / "device/sm70.json.gz"
        data = json.loads(gzip.decompress(path.read_bytes()))
        data["checks"][0]["outputs_sha256"] = "0" * 64
        with TemporaryDirectory() as td:
            p = Path(td) / path.name
            p.write_bytes(gzip.compress(json.dumps(data).encode()))
            with self.assertRaisesRegex(ValueError, "Output digest"):
                list(read(p))

    def test_holdouts_cannot_train_the_model(self):
        exp, table = next(read(EVIDENCE / "device/sm75.json.gz"))
        key = next(iter(exp.holdouts()))[0]
        table[key] = (table[key][0] + 1,) + table[key][1:]
        with self.assertRaisesRegex(ValueError, "prediction mismatches 1 "):
            recover(exp, table)

    @unittest.skipUnless(shutil.which("ptxas") and shutil.which("nvdisasm"), "Optional PTX tools")
    def test_independent_reconstruction(self):
        reference = matrix()
        if tool_versions() != reference["tools"]:
            self.skipTest("Exact reconstruction test requires the archived CUDA tool versions")
        # Deliberately exclude the assembler, templates, catalog and archived results.
        with TemporaryDirectory() as tmp:
            clean = Path(tmp)
            for folder in ("ptx", "research"):
                shutil.copytree(
                    ROOT / folder, clean / folder, ignore=shutil.ignore_patterns("__pycache__")
                )
            p = subprocess.run(
                [sys.executable, "-B", "-S", "-m", "research", "derive"],
                cwd=tmp,
                capture_output=True,
                timeout=240,
            )
            self.assertEqual(p.returncode, 0, p.stderr.decode(errors="replace")[-1000:])
            out = clean / "build/derive"
            self.assertEqual(json.loads((out / "compiler.json").read_bytes()), reference)
            self.assertEqual(len(list((out / "kernels").glob("*.cubin"))), 8)
            for template in (ROOT / "templates").glob("*.elf.in"):
                self.assertEqual(
                    template.read_bytes(), (out / "templates" / template.name).read_bytes()
                )


if __name__ == "__main__":
    unittest.main()
