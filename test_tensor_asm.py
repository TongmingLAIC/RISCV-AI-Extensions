"""Run with python -m unittest -v. The nvdisasm test is optional."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from demo import blackwell, hopper
import gpu_check
from tensor_asm import Assembler, ROOT, main, sha, verify


class PublicExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asm = Assembler()

    def test_scope(self):
        self.assertEqual(
            {(r["arch"], r["name"]) for r in self.asm.find()},
            {
                ("sm70", "HMMA.884.F32.F32.STEP0"),
                ("sm75", "IMMA.8816.S8.S8"),
                ("sm86", "HMMA.16816.F32"),
                ("sm86", "HMMA.SP.16816.F32"),
                ("sm90a", "HGMMA.SP.64x8x32.F32"),
                ("sm90a", "HGMMA.SP.REGOFFSET.64x8x32.F32"),
                ("sm120a", "MXQMMA.SF.16832.F32.S2_6.S2_6.E8"),
            },
        )
        self.assertEqual(len(self.asm.rows), 7)
        self.assertEqual(len(self.asm.templates), 6)
        self.assertEqual(
            {p.name for p in (ROOT / "templates").iterdir()},
            {k + ".elf.in" for k in self.asm.templates},
        )

    def test_roundtrip(self):
        for r in self.asm.find():
            a, name = r["arch"], r["name"]
            with self.subTest(arch=a, name=name):
                self.assertEqual(self.asm.select(a, **r["operation"])["name"], name)
                blob, info = self.asm.generate(a, name, cubin=True)
                word, _ = self.asm.generate(a, info["assembly"])
                t = self.asm.templates[r["template"]]
                pos = t["offset"]
                self.assertEqual(blob[:4], b"\x7fELF")
                self.assertEqual(len(word), 16)
                self.assertEqual(blob[pos : pos + 16], word)
                self.assertEqual(sha(blob[:pos] + bytes(16) + blob[pos + 16 :]), t["sha256"])
                self.assertEqual(sha(blob), r["hardware_sha256"])
                self.assertEqual(info["hardware_match"], "default")

    def test_research_examples(self):
        self.assertEqual(hopper(self.asm), 74)
        self.assertEqual(blackwell(self.asm), 35.0)
        row = self.asm.select("SM_120a", input="q2.6", acc="fp32")
        word, info = self.asm.generate("sm120a", row["name"])
        self.assertEqual(word.hex(), "7e7404040e001071083e000000de4f00")
        self.assertIsNone(info["hardware_match"])

    def test_archived_device_runs(self):
        runs = gpu_check.offline()
        self.assertEqual([len(r["checks"]) for r in runs], [2, 2, 4, 6, 3])
        checks = [c for r in runs for c in r["checks"]]
        self.assertEqual(sum(c["components"] for c in checks), 4224)
        pair = [c for c in checks if c["case"] == "layout"]
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair[0]["input_sha256"], pair[1]["input_sha256"])
        self.assertNotEqual(pair[0]["output_sha256"], pair[1]["output_sha256"])

    def test_wrong_device_result_fails(self):
        def zero_buffer(blob, src, size, threads):
            return bytes(size)

        for arch in gpu_check.TARGET.values():
            with self.subTest(arch=arch), self.assertRaisesRegex(ValueError, "mismatch"):
                gpu_check.check(self.asm, arch, zero_buffer)

    def test_register_change(self):
        name = self.asm.select("sm86", sparse=False)["name"]
        a, info = self.asm.generate("sm86", name + " R8, R12, R16, R20", cubin=True)
        b, other = self.asm.generate("sm86", name + " R8, R28, R16, R20", cubin=True)
        self.assertEqual(
            [i for i, (x, y) in enumerate(zip(a, b)) if x != y], [info["offset"] + 3]
        )
        self.assertIsNone(other["hardware_match"])

    def test_ambiguous_or_unpublished_forms_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "dense"):
            self.asm.select("sm86", input="fp16")
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.asm.select("sm90a", sparse=True)
        with self.assertRaises(ValueError):
            self.asm.generate("sm120a", "UNLISTED")
        with self.assertRaises(ValueError):
            self.asm.generate("sm86", "HMMA.16816.F32 R8, R10, R16, R20", cubin=True)
        with self.assertRaises(ValueError):
            self.asm.generate("sm90a", "HGMMA.SP.64x8x32.F32 R8", cubin=True)
        with self.assertRaises(ValueError):
            self.asm.select("sm120a", input="int8")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ) as output:
            path = Path(tmp) / "example.cubin"
            args = ["-a", "sm120a", "--input", "q2.6", "-o", str(path), "--json"]
            self.assertEqual(main(args), 0)
            record = json.loads(output.getvalue())
            self.assertEqual(record["sha256"], sha(path.read_bytes()))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(args)
            self.assertEqual(record["sha256"], sha(path.read_bytes()))

    @unittest.skipUnless(shutil.which("nvdisasm"), "Optional CUDA binary tools")
    def test_disassembler(self):
        for r in self.asm.find():
            for kernel in (False, True):
                with self.subTest(form=r["name"], cubin=kernel):
                    self.assertTrue(
                        verify(*self.asm.generate(r["arch"], r["name"], cubin=kernel))
                    )
        self.assertTrue(
            verify(*self.asm.generate("sm120a", self.asm.check["instruction"], cubin=True))
        )


if __name__ == "__main__":
    unittest.main()
