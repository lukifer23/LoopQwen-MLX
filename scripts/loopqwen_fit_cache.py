"""Rebuild or retire indexed activation caches from closed historical fits."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from loopqwen.evaluation.mechanism import unpack
from loopqwen.io import digest, read, save
from loopqwen.research import source_copy_fit
from loopqwen.research.content_read_fit import build
from loopqwen.research.learner_prefix_fit import extract
from loopqwen.shared_query_assistant import SharedQueryAssistant
from scripts.middle_depth_budget import worker

STUDIES = ("learner-prefix-fit-01", "content-read-fit-01", source_copy_fit.NAME)
REPORT = Path("docs/measurements/loopqwen-v2/storage")


def run(name, action):
    root = Path("research/results") / name
    registration = root / "registration.json"
    spec = read(registration)
    ident = digest(registration)
    if read(root / "fit.json")["registration"] != ident:
        raise ValueError("Published fit differs from registration")
    index = root / "feature-index.json.gz"
    expected = unpack(index)
    training = Path(spec["training"])
    if digest(training) != spec["sources"][str(training)]:
        raise ValueError("Original training stream differs")
    rows = unpack(training)
    if len(rows) != len(expected) or any(
        w["id"] != r["id"] for w, r in zip(rows, expected, strict=True)
    ):
        raise ValueError("Source order differs")
    folder = Path("checkpoints/research") / name / ident
    if action == "evict" and (
        not folder.exists() or not any(folder.glob("*.safetensors"))
    ):
        return
    with (
        TemporaryDirectory() as tmp,
        worker(
            "restore",
            name,
            root=Path(tmp) / "worker",
            budgets={"restore": spec["limits"]["wall_seconds"]},
        ) as guard,
    ):
        if name == source_copy_fit.NAME:
            model = source_copy_fit.build(spec)
        elif name == "content-read-fit-01":
            model = build(spec)
        else:
            model = SharedQueryAssistant(
                spec["checkpoint"], Path("research/results") / spec["parent"]
            )._tool_model
        target = folder if action == "restore" else Path(tmp) / "probe"
        target.mkdir(parents=True, exist_ok=True)
        if action == "restore":
            selected = list(range(len(rows)))
        else:
            selected = sorted({0, len(rows) // 2, len(rows) - 1})
        for i in selected:
            if name == source_copy_fit.NAME:
                (generated,) = source_copy_fit.features(
                    model, [rows[i]], spec, target, SimpleNamespace(check=guard)
                )
            else:
                (generated,) = extract(
                    model, [rows[i]], target, SimpleNamespace(check=guard)
                )
            if generated != expected[i]:
                raise ValueError(f"Generation differs from archived index at row {i}")
        if action == "evict":
            hashes = {r["file"]: r["sha256"] for r in expected}
            if (
                folder.is_symlink()
                or any(Path(n).name != n for n in hashes)
                or not {p.name for p in folder.glob("*.safetensors")} <= set(hashes)
            ):
                raise ValueError("Unexpected cache contents")
            total = 0
            for filename, sha in hashes.items():
                p = folder / filename
                if not p.exists():
                    continue
                if p.is_symlink() or not p.is_file() or digest(p) != sha:
                    raise ValueError(p)
                total += p.stat().st_size
            save(
                REPORT / (name + "-eviction.json"),
                {
                    "cache": str(folder),
                    "bytes": total,
                    "files": len(hashes),
                    "index": digest(index),
                    "data": digest(training),
                    "registration": ident,
                    "verified_rebuild_rows": selected,
                },
            )
            # Optimizer generations and latest.json share the parent directory.
            # Unlink only individually validated, indexed activation tensors.
            for filename in hashes:
                (folder / filename).unlink(missing_ok=True)
        print(name, action, len(selected), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("evict", "restore"))
    p.add_argument("study", choices=STUDIES)
    args = p.parse_args()
    run(args.study, args.action)
