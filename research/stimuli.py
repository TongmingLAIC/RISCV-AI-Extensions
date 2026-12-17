"""Physical input probes. No routing table or expected accumulator is used here."""

from dataclasses import dataclass
import random
import struct

from .common import need


@dataclass
class Tile:
    a: list
    b: list
    c: list
    meta: list
    sa: list
    sb: list


class Experiment:
    def __init__(self, row):
        self.row = row
        self.arch = row["arch"]
        self.name = row["name"]
        self.group = self.arch == "sm90a"
        self.mx = self.arch == "sm120a"
        self.integer = self.arch == "sm75"
        self.sparse = row["operation"]["sparse"]
        self.k = int(row["operation"]["shape"].split("x")[-1])
        self.lanes = 128 if self.group else 32
        self.nd = 2 if self.arch in ("sm70", "sm75") else 4
        self.format = "i" if self.integer else "f"
        self.one = 64 if self.mx else 1
        # Number of physical elements, not logical dense dimensions.
        if self.group:
            self.na, self.nb = 1024, 256
        else:
            _, a, b, _ = row["widths"]
            elems = 4 if self.integer or self.mx else 2
            self.na, self.nb = self.lanes * a * elems, self.lanes * b * elems
        self.nc = self.nd * self.lanes
        self.ne = self.lanes * 8 if self.sparse else 0
        self.ns = 128 if self.mx else 0

    def zero(self):
        return Tile(
            [0] * self.na,
            [0] * self.nb,
            [0] * self.nc,
            [4] * self.ne,
            [127] * self.ns,
            [127] * self.ns,
        )

    def probes(self):
        v = self.zero()
        v.c = list(range(1, self.nc + 1))
        yield "accumulator", v
        # Probe one physical B element. Two base-64 digits label its A partner.
        # The reserved label zero means that B did not contribute to the output.
        for mask in [4, 14] if self.sparse else [4]:
            for shift in (0, 6):
                labels = [(i + 1) >> shift & 63 for i in range(self.na)]
                for j in range(self.nb):
                    v = self.zero()
                    v.a = labels
                    v.b[j] = self.one
                    v.meta = [mask] * self.ne
                    yield f"pair/{mask}/{shift}/{j}", v
        if self.sparse:
            # 0x4 selects positions 0,1 and 0xe selects 2,3. Encode metadata
            # addresses in bit planes and observe the first pair of each quartet.
            for bit in range((self.ne - 1).bit_length()):
                bits = [4 if i >> bit & 1 else 14 for i in range(self.ne)]
                # The two physical pairs of a quartet can be separated on SM86.
                for start in range(0, self.nb, 4 if self.group else 2):
                    v = self.zero()
                    v.a = [1] * self.na
                    v.b[start : start + 2] = [1, 1]
                    v.meta = bits
                    yield f"metadata/{bit}/{start}", v
        if self.mx:
            for side in ("sa", "sb"):
                for bit in range((self.ns - 1).bit_length()):
                    v = self.zero()
                    v.a = [64] * self.na
                    v.b = [64] * self.nb
                    setattr(v, side, [127 + (i >> bit & 1) for i in range(self.ns)])
                    yield f"scale/{side}/{bit}", v

    def holdouts(self):
        # These inputs never participate in the inference procedure.
        for seed in (811, 1637, 4129):
            rng = random.Random(seed)
            limit = 64 if self.mx else 4
            v = self.zero()
            v.a = [rng.randint(-limit, limit) for _ in v.a]
            v.b = [rng.randint(-limit, limit) for _ in v.b]
            v.c = [rng.randint(-3, 3) for _ in v.c]
            v.meta = [rng.choice((4, 8, 12, 9, 13, 14)) for _ in v.meta]
            v.sa = [rng.randint(126, 128) for _ in v.sa]
            v.sb = [rng.randint(126, 128) for _ in v.sb]
            yield f"holdout/{seed}", v

    def encode(self, v):
        def pack(fmt, values):
            return struct.pack(f"<{len(values)}{fmt}", *values)

        fmt = "b" if self.mx or self.integer else "e"
        a, b, c = pack(fmt, v.a), pack(fmt, v.b), pack(self.format, v.c)
        e = bytes(x + (y << 4) for x, y in zip(v.meta[::2], v.meta[1::2]))
        stride = 20 if self.group else 80 if self.mx else 512
        buf = bytearray(self.lanes * stride)

        def put(offset, src):
            width = len(src) // self.lanes
            need(
                len(src) == width * self.lanes and offset + width <= stride, "Lane input overflow"
            )
            for t in range(self.lanes):
                p = t * stride + offset
                buf[p : p + width] = src[t * width : (t + 1) * width]

        if self.group:
            put(0, c)
            put(16, e)
            return a + b + bytes(buf)
        if self.mx:
            put(0, a)
            put(16, b)
            put(32, c)
            put(68, bytes(v.sa))
            put(72, bytes(v.sb))
        else:
            # Registers R24, R40, R56, R72 relative to the window starting at R8.
            put(64, a)
            put(128, b)
            put(192, c)
            if self.sparse:
                put(256, e)
        return bytes(buf)

    def read_d(self, output):
        if self.mx or self.group:
            return output
        return b"".join(output[t * 512 : t * 512 + 4 * self.nd] for t in range(self.lanes))

    def decode(self, raw):
        return struct.unpack(f"<{self.nc}{self.format}", raw)
