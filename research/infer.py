"""Infer per-output fragment routes from physical responses and score separate holdouts."""

import math
from .common import need


def infer(exp, probes):
    """No holdout is used here. Each recovered term stores physical (A,B) indices."""
    n = exp.nc
    accumulators = [int(v) - 1 for v in probes["accumulator"]]
    need(sorted(accumulators) == list(range(n)), "C labels were not a permutation")
    routes = [dict(c=c, pairs=[], groups=[]) for c in accumulators]
    for j in range(exp.nb):
        for mask in [4, 14] if exp.sparse else [4]:
            lo = probes[f"pair/{mask}/0/{j}"]
            hi = probes[f"pair/{mask}/6/{j}"]
            for out, (x, y) in enumerate(zip(lo, hi)):
                x, y = x * exp.one, y * exp.one
                need(
                    x == int(x) and y == int(y) and 0 <= x < 64 and 0 <= y < 64,
                    "Invalid radix label",
                )
                label = int(x) + 64 * int(y)
                if not label:
                    continue
                need(label <= exp.na, "A index out of range")
                routes[out]["pairs"].append((label - 1, j, mask))
    for i, row in enumerate(routes):
        pairs = row["pairs"]
        need(
            len(pairs) == exp.k and len(set(j for _, j, _ in pairs)) == exp.k,
            "B coverage mismatch",
        )
        if exp.sparse:
            first = [(a, j) for a, j, m in pairs if m == 4]
            second = {a: j for a, j, m in pairs if m == 14}
            need(
                len(first) == len(second) == exp.k // 2
                and {a for a, j in first} == second.keys(),
                "A partner mismatch",
            )
            for pos in range(0, len(first), 2):
                a, start = first[pos]
                b, next_j = first[pos + 1]
                need(
                    next_j == start + 1 and start % 2 == 0 and second[b] == second[a] + 1,
                    "Unaligned B pair",
                )
                quartet = [start, next_j, second[a], second[b]]
                index = 0
                for bit in range((exp.ne - 1).bit_length()):
                    value = probes[f"metadata/{bit}/{start}"][i]
                    need(value in (0, 2), "Metadata response must select zero or two products")
                    index |= int(value == 2) << bit
                need(index < exp.ne, "Metadata index out of range")
                row["groups"].append((a, b, quartet, index))
            del row["pairs"]
        else:
            row["pairs"] = [(a, j) for a, j, _ in pairs]
        if exp.mx:
            for role in ("sa", "sb"):
                index = 0
                for bit in range((exp.ns - 1).bit_length()):
                    val = probes[f"scale/{role}/{bit}"][i]
                    need(val in (exp.k, 2 * exp.k), "Scale response was not a factor of two")
                    index |= int(val == 2 * exp.k) << bit
                row[role] = index
    return routes


def predict(routes, tile):
    values = []
    for r in routes:
        if r["groups"]:
            total = 0
            for a, b, indices, idx in r["groups"]:
                selector = tile.meta[idx]
                total += tile.a[a] * tile.b[indices[selector & 3]]
                total += tile.a[b] * tile.b[indices[selector >> 2]]
        else:
            total = sum(tile.a[a] * tile.b[b] for a, b in r["pairs"])
        if "sa" in r:
            # Two signed Q2.6 fragments and two exponent bytes with unit code 127.
            total = math.ldexp(total, tile.sa[r["sa"]] + tile.sb[r["sb"]] - 2 * (127 + 6))
        values.append(total + tile.c[r["c"]])
    return values


def recover(exp, table):
    train = {k: v for k, v in table.items() if not k.startswith("holdout/")}
    routes = infer(exp, train)
    results = []
    for name, tile in exp.holdouts():
        expected = predict(routes, tile)
        actual = table[name]
        need(len(expected) == len(actual) == exp.nc, "Invalid output shape")
        errors = [(i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        need(not errors, f"{exp.name} {name} prediction mismatches {len(errors)} {errors[:2]}")
        results.append(dict(case=name, outputs=len(actual), errors=len(errors)))
    return routes, dict(
        arch=exp.arch,
        name=exp.name,
        probes=len(train),
        outputs=exp.nc,
        holdouts=results,
        metadata_indices=len({g[3] for r in routes for g in r["groups"]}),
        scale_a=len({r["sa"] for r in routes if "sa" in r}),
        scale_b=len({r["sb"] for r in routes if "sb" in r}),
    )
