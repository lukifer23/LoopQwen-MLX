"""Frozen read-only Git transfer after selecting the shared checkpoint on open development."""

import argparse
import random
import subprocess
import tempfile
from pathlib import Path
from loopqwen.io import read, save
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_panel import Reader
from scripts.procedure_transfer import git_world
from scripts.middle_depth_budget import worker


def build():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(16):
            repo = Path(tmp) / str(i)
            repo.mkdir()
            w = git_world(repo, 9000 + i)
            for e in (0, 1):
                queries = [r for r in w["rows"] if r["edition"] == e]
                parents = queries[0]["parents"]
                lines = []
                for parent in parents:
                    for path in w["files"]:
                        blob = parent + ":" + path
                        found = subprocess.check_output(
                            ["git", "-C", repo, "cat-file", "blob", blob], text=True
                        ).strip()
                        lines.append(f"At {parent[:7]}, {path} contains {found}.")
                random.Random(i).shuffle(lines)
                # A list of files can be rendered once then forked into four queries.
                doc = (
                    "Repository file contents follow.\n"
                    + "\n".join(lines)
                    + f"\nThe merge {queries[0]['revision'][:7]} has ordered parents {parents[0][:7]} then {parents[1][:7]}.\n"
                )
                for q in queries:
                    rank, file = q["query"].split("^")[1].split(":")
                    prompt = (
                        doc
                        + f"What does the file {file} contain in parent {rank} of this merge? Answer with the file contents.\nAnswer:"
                    )
                    rows.append(
                        dict(
                            world=i,
                            edition=e,
                            rank=int(rank),
                            file=file,
                            doc=doc,
                            prompt=prompt,
                            gold=q["actual"],
                            last_mention=next(
                                l.split()[-1].rstrip(".")
                                for l in reversed(lines)
                                if file in l
                            ),
                            modal="A",
                            revision=q["revision"],
                        )
                    )
    save(ROOT / "git-holdout.json", rows)


def evaluate(arm):
    with worker("procedure", "git-holdout-" + arm, root=OUT, budgets=BUDGET) as guard:
        reader = Reader(arm)
        results = []
        for row in read(ROOT / "git-holdout.json"):
            pred = reader.decode(row["prompt"], "completion", 12, guard)
            results.append(
                dict(
                    **row,
                    **pred,
                    correct=pred["delivered"].strip().rstrip(".") == row["gold"],
                )
            )
        save(
            OUT / "git-holdout" / (arm + ".json"),
            dict(identity=reader.identity, rows=results),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "evaluate"))
    p.add_argument("--arm", default="base")
    a = p.parse_args()
    build() if a.action == "build" else evaluate(a.arm)
