"""Reconcile actual teacher targets and both optimization traces with enrolled prefixes."""

import argparse
import math
from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import FOLDER, MODES
from scripts.generalist_anchor_fit import PACK, SOFT, corpus
from scripts.generalist_delivery_fit import positions


def reference():
    rows = corpus()
    teacher = read(FOLDER / "teacher.json")
    stats = defaultdict(Counter)
    for offset in range(0, len(rows), PACK):
        path = SOFT / f"{offset:04d}.json"
        if teacher["packs"][str(path)] != digest(path):
            raise ValueError("Teacher probabilities changed")
        for row, soft in zip(
            rows[offset : offset + PACK], read(path)["rows"], strict=True
        ):
            available = positions(row)
            at = soft["positions"]
            if len(at) != len(set(at)) or set(at) - set(available):
                raise ValueError("Teacher selected an unsupervised position")
            for i, ids, mass in zip(at, soft["ids"], soft["mass"], strict=True):
                if (
                    len(ids) != 8
                    or len(mass) != 8
                    or len(set(ids)) != 8
                    or not all(math.isfinite(p) and 0 <= p <= 1 for p in mass)
                    or sum(mass) > 1.00001
                    or row["a"][i] not in ids
                    or mass[ids.index(row["a"][i])] != max(mass)
                ):
                    raise ValueError("Invalid class distribution or target alignment")
            stats[row["family"]].update(
                dict(
                    cases=1,
                    answer_positions=len(available),
                    sampled=soft["sampled"],
                    selected=len(at),
                    with_soft=bool(at),
                )
            )
            row["soft_count"] = len(at)
    if sum(v["selected"] for v in stats.values()) != teacher["selected"]:
        raise ValueError("Teacher target total differs from pack-level counts")
    save(
        FOLDER / "teacher-positions.json",
        dict(
            teacher=digest(FOLDER / "teacher.json"),
            families=stats,
            targets=sum(v["answer_positions"] for v in stats.values()),
            selected=sum(v["selected"] for v in stats.values()),
            rows_with_soft=sum(v["with_soft"] for v in stats.values()),
            scope="Verified raw top-eight rows against each exact supervised corpus position, including argmax agreement, unique vocabulary IDs and finite probability masses.",
        ),
    )
    return rows


def measure(mode):
    rows = reference()
    tag = f"anchor-{mode}-12031"
    repeated_identity = None
    if mode == "repeat":
        from scripts.generalist_rehearsal_repeat import PIN, TAG, material

        reordered, repeated_identity = material()
        if repeated_identity != read(PIN):
            raise ValueError("Independent fit differs from its enrollment")
        rows = [dict(rows[r["original_index"]], original_index=r["original_index"]) for r in reordered]
        tag = TAG
    refs = {}
    totals = defaultdict(Counter)
    probes = {}
    for end in range(PACK, len(rows) + 1, PACK):
        path = FOLDER / "fit" / f"{tag}-{end}.json"
        p = read(path)
        identity = p["identity"]
        if repeated_identity is None:
            matches = identity["mode"] == mode and identity["labels"] == digest(FOLDER / "teacher.json")
        else:
            matches = all(identity[k] == v for k, v in repeated_identity.items())
        if p["updates"] != end or not matches:
            raise ValueError("Unexpected model or teacher cursor")
        refs[str(path)] = digest(path)
        for step, (r, t) in enumerate(
            zip(p["records"], rows[end - PACK : end], strict=True), end - PACK + 1
        ):
            if repeated_identity and r["original_index"] != t["original_index"]:
                raise ValueError("Shuffled source binding differs from the optimizer input")
            if (
                r["step"],
                r["family"],
                r["source"],
                r["sequence"],
                r["targets"],
                r["soft_targets"],
            ) != (
                step,
                t["family"],
                t["source"],
                len(t["p"]) + len(t["a"]) - 1,
                len(positions(t)),
                t["soft_count"],
            ):
                raise ValueError("Optimizer exposure differs from enrolled source")
            expected = r["positive"] + (r["kl"] if mode == "anchored" else 0.0)
            if not math.isclose(r["loss"], expected, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError("Observed objective differs from its two terms")
            c = totals[t["family"]]
            c["updates"] += 1
            for name in (
                "sequence",
                "targets",
                "soft_targets",
                "seconds",
                "positive",
                "kl",
            ):
                c[name] += r[name]
            if "gradient_components" in r:
                probes[t["family"]] = dict(
                    step=step, source=r["source"], **r["gradient_components"]
                )
    result = dict(
        packs=refs,
        teacher=digest(FOLDER / "teacher.json"),
        parent=p["identity"]["parent"],
        mode=mode,
        updates=len(rows),
        optimizer_seconds=p["seconds"],
        gate=p["gate"],
        families=totals,
        first_eligible_gradients=probes,
    )
    save(FOLDER / (mode + "-exposure.json"), result)
    print(
        mode, len(rows), p["seconds"], sum(v["soft_targets"] for v in totals.values())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("teacher", *MODES, "repeat"))
    selected = parser.parse_args().action
    reference() if selected == "teacher" else measure(selected)
