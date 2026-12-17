"""Collect or replay raw per-lane results for the seven approved kernels only."""

import base64
import gzip
import hashlib
import json
import struct
from itertools import chain

from .common import need, sha
from .stimuli import Experiment


def inputs(exp, abi, digest):
    for name, tile in chain(exp.probes(), exp.holdouts()):
        data = exp.encode(tile)
        need(len(data) == abi["src_bytes"], "Wrong input ABI")
        digest.update(name.encode() + b"\0" + struct.pack("<I", len(data)) + data)
        yield name, data


def collect(asm, arch, launch):
    records = []
    for row in asm.find(arch):
        exp = Experiment(row)
        blob, info = asm.generate(arch, exp.name, cubin=True)
        need(
            info["hardware_match"] == "default" and sha(blob) == row["hardware_sha256"],
            "Unverified kernel",
        )
        abi = info["abi"]
        digest = hashlib.sha256()
        raw = bytearray()
        count = 0
        for name, data in inputs(exp, abi, digest):
            answer = launch(blob, data, abi["dst_bytes"], abi["threads"])
            need(len(answer) == abi["dst_bytes"], name + " output length")
            raw.extend(exp.read_d(answer))
            count += 1
        records.append(
            dict(
                name=exp.name,
                kernel_sha256=sha(blob),
                inputs_sha256=digest.hexdigest(),
                outputs_sha256=sha(raw),
                launches=count,
                components=exp.nc,
                outputs=base64.b64encode(raw).decode("ascii"),
            )
        )
    return records


def capture(ordinal, path):
    from gpu_check import run_gpu

    data = run_gpu(ordinal, collect)
    path.mkdir(parents=True, exist_ok=True)
    dst = path / (data["arch"] + ".json.gz")
    with dst.open("xb") as f:
        f.write(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    return dst


def read(path):
    from tensor_asm import Assembler

    asm = Assembler()
    data = json.loads(gzip.decompress(path.read_bytes()))
    arch = data["arch"]
    rows = list(asm.find(arch))
    need(rows and path.name == arch + ".json.gz", "Wrong architecture")
    need(
        [r["name"] for r in rows] == [r["name"] for r in data["checks"]], "Incomplete device run"
    )
    for row, record in zip(rows, data["checks"]):
        exp = Experiment(row)
        blob, info = asm.generate(arch, exp.name, cubin=True)
        need(sha(blob) == record["kernel_sha256"], "Kernel mismatch")
        raw = base64.b64decode(record["outputs"], validate=True)
        need(sha(raw) == record["outputs_sha256"], "Output digest mismatch")
        digest = hashlib.sha256()
        stride = exp.nc * 4
        table = {}
        for i, (name, _) in enumerate(inputs(exp, info["abi"], digest)):
            sample = raw[i * stride : (i + 1) * stride]
            need(len(sample) == stride, "Truncated output")
            table[name] = exp.decode(sample)
        need(digest.hexdigest() == record["inputs_sha256"], "Input digest mismatch")
        need(
            len(table) == record["launches"]
            and len(raw) == stride * len(table)
            and exp.nc == record["components"],
            "Incomplete output",
        )
        yield exp, table
