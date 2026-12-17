"""P7. Group distinct words by printed operands, mnemonic and compiler evidence."""

from collections import defaultdict

from .common import need
from .toolchain import MMA


def equivalence(unique, parse, emitted, targets):
    # Preserve differences in printed operands. Hidden scheduling/reuse bits can
    # collide under this key. This is disassembler equivalence, not proof of execution.
    groups = defaultdict(set)
    for word, rendered in unique.items():
        if rendered and MMA.match(rendered):
            name, args = parse(rendered)
            groups[name, tuple(args)].add(word)
    by_family = defaultdict(list)
    for name, args in groups:
        by_family[name.partition(".")[0]].append((name, args))
    rows = []
    for family in sorted(by_family):
        keys = by_family[family]
        names = {name for name, _ in keys}
        rows.append(
            dict(
                family=family,
                words=sum(len(groups[k]) for k in keys),
                operand_classes=len(keys),
                mnemonics=len(names),
                emitted_names=len(names.intersection(emitted)),
            )
        )
    for target in targets:
        name = target["name"]
        sizes = [len(values) for (key, _), values in groups.items() if key == name]
        need(sizes, "Candidate absent from scan")
        target.update(
            words=sum(sizes),
            operand_classes=len(sizes),
            compiler_controls=sorted(emitted.get(name, ())),
        )
        need(
            (target["kind"] == "compiler") == bool(target["compiler_controls"]),
            "Compiler evidence changed for " + name,
        )
    return rows
