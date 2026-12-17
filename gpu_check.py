"""Run the matching public examples on one Linux CUDA device or check archived results offline."""

import argparse
import ctypes as ct
from datetime import datetime, timezone
import json
import platform
import struct
from pathlib import Path

from tensor_asm import Assembler, need, sha

TARGET = {(7, 0): "sm70", (7, 5): "sm75", (8, 6): "sm86", (9, 0): "sm90a", (12, 0): "sm120a"}
ROOT = Path(__file__).resolve().parent


def vectors(row, case, custom=False):
    """Return the exact input, reference output and number of arithmetic results for one CTA."""
    arch = row["arch"]
    sparse = row["operation"]["sparse"]
    k = int(row["operation"]["shape"].split("x")[-1])
    terms = k // 2 if sparse else k
    signed = case == "signed"
    a, b, c = (-1, 2, -2) if signed else (1, 1, 3)
    d = c + terms * a * b

    if arch == "sm90a":
        # Each consecutive group of four FP16 B values has two selected positions.
        aa = struct.pack("<e", a) * 1024
        bb = struct.pack("<e", b) * 256
        meta = [0x44444444] * 128
        if case == "layout":
            bb = struct.pack("<4e", 1, 1, 0, 0) * 64
            meta = [0x44444444 if t % 4 < 2 else 0xEEEEEEEE for t in range(128)]
            # For this tile, standard selects the nonzero pair in all 8 groups.
            # REGOFFSET selects it in 4 groups with exactly the same metadata bytes.
            selected = 8 if row["operation"]["metadata"] == "standard" else 4
            d = c + 2 * selected
        tail = b"".join(struct.pack("<4fI", c, c, c, c, m) for m in meta)
        return aa + bb + tail, struct.pack("<f", d) * 512, 512

    if arch == "sm120a":
        # A = +/-1 and B = 1 in Q2.6. Double the A scale for the signed case.
        aa, bb = bytes([a * 64 & 255]) * 16, b"\x40" * 8
        sa, sb = bytes([128 if signed else 127]) * 4, b"\x7f" * 4
        if not custom:
            lane = bytearray(80)
            lane[:16], lane[16:24] = aa, bb
            lane[32:48] = struct.pack("<4f", c, c, c, c)
            lane[68:72], lane[72:76] = sa, sb
            return bytes(lane) * 32, struct.pack("<f", d) * 128, 128
        need(case == "unit", "Only the recorded custom vector is supported")
        lane = bytearray(512)
        lane[16:48] = b"\x40" * 32
        lane[48:64] = struct.pack("<f", c) * 4
        lane[64:96] = b"\x7f" * 32
        count, fmt = 4, "<f"
    else:
        # Input and output are complete windows of R8..R135. Only D may change.
        lane = bytearray(512)
        integer = arch == "sm75"
        fmt, element = ("<i", "<b") if integer else ("<f", "<e")
        count = row["widths"][0]
        for reg, x in ((24, a), (40, b), (56, c)):
            p = 4 * (reg - 8)
            unit = struct.pack(fmt if reg == 56 else element, x)
            lane[p : p + 64] = unit * (64 // len(unit))
        if sparse:
            lane[256:260] = b"\x44" * 4
    src = bytes(lane) * 32
    lane[: 4 * count] = struct.pack(fmt, d) * count
    return src, bytes(lane) * 32, 32 * count


def cases(asm, arch):
    rows = list(asm.find(arch))
    need(rows, "No examples for this device")
    for row in rows:
        for case in ["unit", "signed", "layout"] if arch == "sm90a" else ["unit", "signed"]:
            yield row, case, False
    if arch == "sm120a":
        yield rows[0], "unit", True


def check(asm, arch, launch=None):
    """Offline mode derives reference hashes without touching the driver."""
    records = []
    for row, case, custom in cases(asm, arch):
        text = asm.check["instruction"] if custom else row["name"]
        blob, info = asm.generate(arch, text, cubin=True)
        abi = info["abi"]
        need(
            info["hardware_match"] == ("blackwell_check" if custom else "default"),
            "Unknown executable",
        )
        src, expected, n = vectors(row, case, custom)
        need(
            len(src) == abi["src_bytes"] and len(expected) == abi["dst_bytes"],
            "ABI size mismatch",
        )
        need(abi["threads"] in (32, 128) and abi["grid_x"] == 1, "Unexpected launch shape")
        if custom:
            need(
                sha(src) == asm.check["input_sha256"]
                and sha(expected) == asm.check["output_sha256"],
                "Custom vector does not match the reference record",
            )
        observed = (
            expected if launch is None else launch(blob, src, len(expected), abi["threads"])
        )
        if observed != expected:
            offset = next(i for i, (x, y) in enumerate(zip(observed, expected)) if x != y)
            raise ValueError(f"{text} {case} mismatch at output byte {offset}")
        records.append(
            dict(
                name=row["name"],
                case="custom" if custom else case,
                components=n,
                cubin_sha256=sha(blob),
                input_sha256=sha(src),
                output_sha256=sha(observed),
            )
        )
    return records


def driver():
    """Use the CUDA Driver API directly. No CUDA toolkit or Python bindings are required."""
    lib = ct.CDLL("libcuda.so.1")
    ptr, idx, addr, size = ct.c_void_p, ct.c_int, ct.c_uint64, ct.c_size_t
    sig = {
        "cuInit": [idx],
        "cuDeviceGet": [ct.POINTER(idx), idx],
        "cuDriverGetVersion": [ct.POINTER(idx)],
        "cuDeviceGetName": [ptr, idx, idx],
        "cuDeviceComputeCapability": [ct.POINTER(idx), ct.POINTER(idx), idx],
        "cuCtxCreate_v2": [ct.POINTER(ptr), idx, idx],
        "cuCtxDestroy_v2": [ptr],
        "cuMemAlloc_v2": [ct.POINTER(addr), size],
        "cuModuleLoadData": [ct.POINTER(ptr), ptr],
        "cuModuleGetFunction": [ct.POINTER(ptr), ptr, ct.c_char_p],
        "cuModuleUnload": [ptr],
        "cuMemcpyHtoD_v2": [addr, ptr, size],
        "cuMemsetD8_v2": [addr, ct.c_ubyte, size],
        "cuLaunchKernel": [ptr, idx, idx, idx, idx, idx, idx, idx, ptr, ptr, ptr],
        "cuCtxSynchronize": [],
        "cuMemcpyDtoH_v2": [ptr, addr, size],
    }
    for fn, args in sig.items():
        getattr(lib, fn).argtypes = args

    def call(fn, *args):
        code = getattr(lib, fn)(*args)
        if code:
            raise RuntimeError(f"{fn} returned CUDA error {code}")

    return call


def run_gpu(ordinal, experiment=check):
    """Run a public experiment in an isolated, short-lived driver context."""
    need(0 <= ordinal < 2**31, "Invalid CUDA device ordinal")
    asm = Assembler()
    call = driver()
    call("cuInit", 0)
    dev, major, minor, version = [ct.c_int() for _ in range(4)]
    name = ct.create_string_buffer(256)
    call("cuDeviceGet", ct.byref(dev), ordinal)
    call("cuDeviceGetName", name, len(name), dev)
    call("cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), dev)
    call("cuDriverGetVersion", ct.byref(version))
    cc = major.value, minor.value
    need(cc in TARGET, f"No public example for compute capability {cc[0]}.{cc[1]}")
    arch = TARGET[cc]
    context = ct.c_void_p()
    call("cuCtxCreate_v2", ct.byref(context), 0, dev)
    try:
        # One private context owns both allocations and releases them on destruction.
        src, dst = ct.c_uint64(), ct.c_uint64()
        limit = 16384
        call("cuMemAlloc_v2", ct.byref(src), limit)
        call("cuMemAlloc_v2", ct.byref(dst), limit)
        params = (ct.c_void_p * 2)(ct.addressof(dst), ct.addressof(src))

        def launch(blob, data, out_size, threads):
            need(0 < len(data) <= limit and 0 < out_size <= limit, "Buffer exceeds test bounds")
            module, fn = ct.c_void_p(), ct.c_void_p()
            call("cuModuleLoadData", ct.byref(module), ct.c_char_p(blob))
            try:
                call("cuModuleGetFunction", ct.byref(fn), module, b"tensor_probe")
                call("cuMemcpyHtoD_v2", src, ct.c_char_p(data), len(data))
                call("cuMemsetD8_v2", dst, 255, out_size)
                call("cuLaunchKernel", fn, 1, 1, 1, threads, 1, 1, 0, None, params, None)
                call("cuCtxSynchronize")
                buf = ct.create_string_buffer(out_size)
                call("cuMemcpyDtoH_v2", buf, dst, out_size)
                return buf.raw
            finally:
                call("cuModuleUnload", module)

        records = experiment(asm, arch, launch)
    finally:
        call("cuCtxDestroy_v2", context)
    return dict(
        arch=arch,
        gpu=name.value.decode(),
        cc=f"{cc[0]}.{cc[1]}",
        driver_api=version.value,
        python=platform.python_version(),
        utc=datetime.now(timezone.utc).isoformat(),
        checks=records,
    )


def offline():
    runs = json.loads((ROOT / "gpu_results.json").read_bytes())
    need([r["arch"] for r in runs] == list(TARGET.values()), "Missing or duplicate architecture")
    asm = Assembler()
    for r in runs:
        arch = r["arch"]
        need(check(asm, arch) == r["checks"], f"Offline digest mismatch on {arch}")
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", type=int, help="CUDA device ordinal, for example 0")
    mode.add_argument(
        "--offline", action="store_true", help="Check the five recorded results without CUDA"
    )
    p.add_argument(
        "--json", action="store_true", help="Emit a JSON array including input and output hashes"
    )
    args = p.parse_args()
    try:
        runs = offline() if args.offline else [run_gpu(args.device)]
        if args.json:
            print(json.dumps(runs, indent=2))
        else:
            print(
                "Offline comparison with archived GPU runs"
                if args.offline
                else "Live CUDA execution"
            )
            for r in runs:
                count = sum(c["components"] for c in r["checks"])
                print(
                    r["arch"], r["gpu"], len(r["checks"]), "checks,", count, "components passed"
                )
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
