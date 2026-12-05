"""Train matched book and technical-document rehearsal continuations on native MLX."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx_lm.tokenizer_utils import load

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_delivery_fit import positions
from scripts.generalist_material import DATA, EXT, OUT, ROOT
from scripts.generalist_optimizer import train
from scripts.generalist_prose_repair import ARM as BOOK
from scripts.generalist_prose_repair import DATASET, SOURCE
from scripts.generalist_prose_repair import PIN as PRIOR
from scripts.generalist_trajectory_fit import trajectory_loss

DESIGN = ROOT / "technical-rehearsal.md"
PIN = DESIGN.with_suffix(".json")
FOLDER = OUT / DESIGN.stem
MODES = {"mixed-48109": 48109, "book-59117": 59117, "mixed-59117": 59117}
ARMS = {mode: f"nonfiction-{mode}-512-q8" for mode in MODES}
LIMIT = ("technical-rehearsal-eval", 1800)


def path(mode):
    return DATA / (ARMS[mode] + ".json")


def spans(ids):
    return {tuple(ids[i : i + 32]) for i in range(len(ids) - 31)}


def build():
    prior = read(PRIOR)
    if digest(DATASET) != prior["training"] or digest(SOURCE) != prior["parent"]:
        raise ValueError("G11 source or parent changed")
    retention = DATA / "retention.json"
    reg = read(ROOT / "retention.json")
    if digest(retention) != reg["sha256"]:
        raise ValueError("Different retention sources")
    held = set()
    for row in read(retention):
        if "p" in row:
            held.update(spans(row["p"] + row["answers"][0]))
    names = {Path(p).name for p in reg["sources"]}
    tok = load(local_snapshot())
    rng = random.Random(48109)
    sources = read(Path("research/experiments/fullrank-reasoning-01.json"))[
        "anchor_files"
    ]
    candidates = {}
    for name, source in sorted(sources.items()):
        p = EXT / "distillation-prose" / name
        if name in names or digest(p) != source["sha256"]:
            raise ValueError(p)
        ids = tok.encode(p.read_text(), add_special_tokens=False)
        options = []
        for start in range(0, len(ids) - 159, 160):
            window = ids[start : start + 160]
            if not held.intersection(spans(window)):
                options.append(
                    {
                        "compact": window[:96],
                        "a": window[96:],
                        "family": "raw-technical",
                        "source": name,
                        "token_offset": start,
                    }
                )
        rng.shuffle(options)
        candidates[name] = options
    replacements = []
    while len(replacements) < 128:
        available = [group for group in candidates.values() if group]
        if not available:
            raise ValueError("Insufficient disjoint training passages")
        for group in available:
            if len(replacements) < 128:
                replacements.append(group.pop())
    books = read(DATASET)
    indices = defaultdict(list)
    for idx, row in enumerate(books):
        if row["family"] == "raw-book":
            if held.intersection(spans(row["compact"] + row["a"])):
                raise ValueError("Book overlap with retention")
            indices[row["source"]].append(idx)
    if len(indices) != 64 or any(len(v) != 4 for v in indices.values()):
        raise ValueError("Different book exposure")
    mixed = list(books)
    replace = sorted(i for v in indices.values() for i in rng.sample(v, 2))
    for i, row in zip(replace, replacements, strict=True):
        mixed[i] = row
    order = list(range(512))
    random.Random(59117).shuffle(order)
    outputs = {}
    for mode, seed in MODES.items():
        ordered = mixed if mode.startswith("mixed") else books
        schedule = [ordered[i] for i in (order if seed == 59117 else range(512))]
        output = path(mode)
        save(output, schedule)
        counts = Counter(r["family"] for r in schedule)
        targets = sum(len(positions(r)) for r in schedule)
        shifted = sum(len(r["compact"]) + len(r["a"]) - 1 for r in schedule)
        if (len(schedule), targets, shifted) != (512, 24808, 114305):
            raise ValueError("Unmatched objective exposure")
        outputs[mode] = {
            "training": digest(output),
            "counts": counts,
            "targets": targets,
            "shifted": shifted,
        }
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "training_source": digest(DATASET),
            "parent": digest(SOURCE),
            "reused_arm": BOOK,
            "retention": digest(retention),
            "code": digest(Path(__file__)),
            "loss": digest(Path("scripts/generalist_trajectory_fit.py")),
            "positions": digest(Path("scripts/generalist_delivery_fit.py")),
            "sources": sources,
            "technical_windows_by_chapter": Counter(r["source"] for r in replacements),
            "schedules": outputs,
        },
    )


def prepare(model):
    grad = nn.value_and_grad(model, trajectory_loss)

    def compute(row):
        p, a = row["compact"], row["a"]
        selected = positions(row)
        loss, grads = grad(
            model,
            mx.array([p + a[:-1]]),
            mx.array([len(p) - 1 + i for i in selected]),
            mx.array([a[i] for i in selected]),
            mx.full((len(selected),), 1 / len(selected), dtype=mx.float32),
        )
        return (
            loss,
            grads,
            {
                "source": row["source"],
                "family": row["family"],
                "targets": len(selected),
                "shifted": len(p) + len(a) - 1,
            },
        )

    return compute


def fit(mode, until):
    pin = read(PIN)
    for file, sha in (
        (DESIGN, pin["design"]),
        (Path(__file__), pin["code"]),
        (path(mode), pin["schedules"][mode]["training"]),
        (SOURCE, pin["parent"]),
        (Path("scripts/generalist_trajectory_fit.py"), pin["loss"]),
        (Path("scripts/generalist_delivery_fit.py"), pin["positions"]),
    ):
        if digest(file) != sha:
            raise ValueError(file)
    train(
        tag="nonfiction-" + mode,
        ident={
            "seed": MODES[mode],
            "enrollment": digest(PIN),
            "mode": mode,
            "parent": pin["parent"],
        },
        parent=SOURCE,
        rows=read(path(mode)),
        until=until,
        pack_size=64,
        releases=(512,),
        log=FOLDER / "fit",
        group_budget=("technical-rehearsal-fit", 900),
        prepare=prepare,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", *MODES))
    parser.add_argument("--until", type=int, default=512)
    args = parser.parse_args()
    if args.phase == "build":
        build()
    else:
        fit(args.phase, args.until)
