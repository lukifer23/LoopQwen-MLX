"""Train one generalist on intermediate targets only where the source independently supports them."""

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
from mlx import nn

from loopqwen.io import digest, read, save
from scripts.generalist_distill import PACK, positions
from scripts.generalist_distill import objective as prose_loss
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.generalist_optimizer import train
from scripts.generalist_trajectory_fit import positions_by_part, trajectory_loss

CHECKED = {
    "worked-arithmetic": "publisher worked solution, all annotated equalities and final value executed",
    "report-arithmetic": "publisher training report and derivation, independently executed at published precision",
    "grounded-reading": "publisher supporting sentence indexes reproduced from presented passages",
}
DESIGN = ROOT / "grounded-work.md"
FOLDER = OUT / "grounded-work"
EVAL_BUDGET = ("generalist-grounded-work-eval", 1800)
FIT_BUDGET = ("generalist-grounded-work-fit", 3400)


def corpus(seed):
    pin = read(ROOT / "trajectory-data.json")
    path = DATA / "trajectory.jsonl"
    if (
        digest(path) != pin["sha256"]
        or read(ROOT / "distill-data.json")["sha256"] != pin["rehearsal_source"]
    ):
        raise ValueError("Unmatched trajectory or retention material")
    rows = list(lines(path))
    if seed != 12031:
        for start in range(0, len(rows), PACK):
            subset = rows[start : start + PACK]
            random.Random(f"trajectory/{seed}/{start}").shuffle(subset)
            rows[start : start + PACK] = subset
    return rows, pin


def teaches_work(row):
    expected = CHECKED.get(row["family"])
    if expected is not None and row["provenance"] != expected:
        raise ValueError("Unrecognized intermediate target provenance")
    return expected is not None


def qualify():
    rows, pin = corpus(12031)
    eligible = {}
    for horizon in (512, 2048):
        counts = defaultdict(Counter)
        for row in rows[:horizon]:
            c = counts[row["family"]]
            c["examples"] += 1
            c["sequence_positions"] += len(row["p"]) + len(row["a"]) - 1
            if row["boundary"] is None:
                hard, soft = positions(row)
                c["answer_or_prose"] += len(hard)
                c["teacher"] += len(soft)
            else:
                work, final = positions_by_part(row)
                c["projected_work"] += len(work)
                c["supervised_work"] += len(work) * teaches_work(row)
                c["answer_or_prose"] += len(final)
        eligible[horizon] = dict(counts)
    packs = [
        read(OUT / "trajectory-fit" / f"trajectory-{mode}-12031-{step}.json")["records"]
        for mode in ("full", "answer")
        for step in range(PACK, 513, PACK)
    ]
    for mode, group in enumerate((packs[:4], packs[4:])):
        for row, record in zip(rows[:512], [r for b in group for r in b], strict=True):
            p = len(positions_by_part(row)[0]) if row["boundary"] is not None else 0
            if (row["prompt_hash"], p, p if mode == 0 else 0) != (
                record["hash"],
                record["work_projected"],
                record["work_supervised"],
            ):
                raise ValueError(
                    "Existing control trained on different inputs or positions"
                )
    result = {
        "cohort": pin["sha256"],
        "design": digest(DESIGN),
        "exposure": eligible,
        "audited_original_updates": 1024,
        "independent_family_evidence": CHECKED,
    }
    save(FOLDER / "qualification.json", result)
    print(
        [
            (h, sum(v["supervised_work"] for v in c.values()))
            for h, c in eligible.items()
        ]
    )


def fit(seed, until):
    q = read(FOLDER / "qualification.json")
    rows, pin = corpus(seed)
    if q["cohort"] != pin["sha256"] or q["design"] != digest(DESIGN):
        raise ValueError("Training qualification differs")
    parent = RELEASE / f"distilled-{seed}-4096.safetensors"
    tag = f"grounded-{seed}"
    ident = {
        "seed": seed,
        "parent": digest(parent),
        "cohort": pin["sha256"],
        "design": digest(DESIGN),
        "implementation": digest(Path(__file__)),
        "trajectory": digest(Path("scripts/generalist_trajectory_fit.py")),
        "distillation": digest(Path("scripts/generalist_distill.py")),
        "runtime": digest(Path("loopqwen/generalist.py")),
    }

    def prepare(model):
        turn = nn.value_and_grad(model, trajectory_loss)
        prose = nn.value_and_grad(model, prose_loss)
        banks = {}

        def compute(row):
            a = row["a"]
            p = row["p"]
            x = mx.array([p + a[:-1]])
            cut = row["boundary"]
            if cut is None:
                source = row["distill_index"]
                start = source // PACK * PACK
                if start not in banks:
                    bankfile = DATA / "soft" / f"{start:05}.safetensors"
                    manifest = read(OUT / "soft" / f"{start:05}.json")
                    if (
                        digest(bankfile) != manifest["sha256"]
                        or manifest["data"] != pin["rehearsal_source"]
                    ):
                        raise ValueError("Different frozen Base distribution")
                    banks[start] = mx.load(str(bankfile))
                bank = banks[start]
                h, t = positions(row)
                work = []
                loss, gradient = prose(
                    model,
                    x,
                    mx.array([len(p) - 1 + i for i in h]),
                    mx.array([a[i] for i in h]),
                    mx.array(t),
                    bank[f"{source - start}.ids"],
                    bank[f"{source - start}.mass"],
                    mx.array(1.2),
                )
                nf = len(h)
                used = False
            else:
                work, final = positions_by_part(row)
                used = teaches_work(row)
                nf = len(final)
                portion = 0.5 if used else 0.0
                sel = work + final
                weights = [portion / len(work)] * len(work) + [
                    (1.0 - portion) / nf
                ] * nf
                loss, gradient = turn(
                    model,
                    x,
                    mx.array([len(p) - 1 + i for i in sel]),
                    mx.array([a[i] for i in sel]),
                    mx.array(weights, dtype=mx.float32),
                )
            return (
                loss,
                gradient,
                {
                    "hash": row["prompt_hash"],
                    "family": row["family"],
                    "sequence": x.shape[1],
                    "work_projected": len(work),
                    "work_supervised": len(work) if used else 0,
                    "answer_or_prose_supervised": nf,
                },
            )

        return compute

    def verify_first(metadata, loss, norm):
        reference = OUT / "trajectory-fit/trajectory-answer-12031-128.json"
        control = read(reference)["records"][0]
        if any(metadata[k] != control[k] for k in metadata):
            raise ValueError(
                "First target differs from its matched answer-only control"
            )
        observed = {"loss": loss, "gradient_norm": norm}
        matches = all(
            math.isclose(v, control[k], rel_tol=0.01, abs_tol=1e-5)
            for k, v in observed.items()
        )
        save(
            FOLDER / "first-gradient.json",
            {
                "reference": digest(reference),
                "observed": observed,
                "control": {k: control[k] for k in observed},
                "hash": metadata["hash"],
                "relative_tolerance": 0.01,
                "absolute_tolerance": 1e-5,
                "passed": matches,
            },
        )
        if not matches:
            raise ValueError("First native update disagrees with its matched control")

    train(
        tag=tag,
        ident=ident,
        parent=parent,
        rows=rows,
        until=until,
        pack_size=PACK,
        releases=(512, 2048),
        log=FOLDER / "fit",
        group_budget=FIT_BUDGET,
        prepare=prepare,
        verify_first=verify_first if seed == 12031 else None,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("qualify", "fit"))
    cli.add_argument("--seed", type=int, choices=(12031, 28019), default=12031)
    cli.add_argument("--until", type=int, choices=(512, 2048), default=512)
    args = cli.parse_args()
    if args.action == "qualify":
        qualify()
    else:
        fit(args.seed, args.until)
