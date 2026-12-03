"""Intervene on the allowance while holding each measured native token trajectory fixed."""

import argparse
from collections import Counter
from itertools import takewhile

from mlx_lm.tokenizer_utils import load

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_content import content
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_score import grade, instruction_flags


def audit(arm):
    cohorts = read(ROOT / "panels.json")["splits"]["development"]
    panel = DATA / "development.json"
    if digest(panel) != cohorts["sha256"]:
        raise ValueError("Development corpus changed")
    world = read(panel)
    tok = load(local_snapshot())
    variants = {}
    scores = {}
    for protocol in ("thinking", "thinking-long"):
        folder = OUT / "generation/development" / protocol / "batch-8" / arm
        batches = [read(p) for p in sorted(folder.glob("*.json"))]
        if any(b["identity"]["cohort"] != cohorts["sha256"] for b in batches):
            raise ValueError("Cohort differs")
        variants[protocol] = [r for b in batches for r in b["rows"]]
        score = read(
            OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
        )
        scores[protocol] = score["rows"]
    output = []
    checklist = []
    for g, short, long, a, b in zip(
        world, *variants.values(), *scores.values(), strict=True
    ):
        if len({r["id"] for r in (g, short, long, a, b)}) != 1:
            raise ValueError("Unpaired request")
        cap = g["cap"]
        ids = long["ids"][:cap]
        visible = tok.decode(ids).partition("</think>")[2].strip()
        capped = len(ids) == cap
        if g["grader"] == "ifeval":
            checklist.append({"gold": g["gold"], "answer": visible})
            ok = supported = None
        else:
            ok = grade(g, visible) and not capped
            supported = content(g, visible)
        common = sum(
            1
            for _ in takewhile(lambda pair: pair[0] == pair[1], zip(short["ids"], ids))
        )
        output.append(
            {
                "id": g["id"],
                "family": g["family"],
                "group": g["group"],
                "cap": cap,
                "long_tokens": len(long["ids"]),
                "common_prefix": common,
                "exact_token_replay": short["ids"] == ids,
                "archived_short": a["primary"],
                "truncated_long": ok,
                "archived_long": b["primary"],
                "truncated_capped": capped,
                "truncated_screen": supported,
            }
        )
    flags = iter(instruction_flags(checklist))
    for r in output:
        if r["truncated_long"] is None:
            r["truncated_screen"] = next(flags)
            r["truncated_long"] = r["truncated_screen"] and not r["truncated_capped"]
    if next(flags, None) is not None:
        raise ValueError("More checker outputs than instructions")
    if any(
        r["exact_token_replay"] and r["archived_short"] != r["truncated_long"]
        for r in output
    ):
        raise ValueError("Identical short trajectories scored differently")

    def summarize(rs):
        pairs = {}
        for x, y in (
            ("archived_short", "truncated_long"),
            ("truncated_long", "archived_long"),
        ):
            pairs[x + " to " + y] = {
                "rescues": sum(r[y] and not r[x] for r in rs),
                "spoils": sum(r[x] and not r[y] for r in rs),
            }
        return {
            "n": len(rs),
            "exact_token_replays": sum(r["exact_token_replay"] for r in rs),
            **{
                k: sum(r[k] for r in rs)
                for k in ("archived_short", "truncated_long", "archived_long")
            },
            "paired": pairs,
        }

    results = {
        "all": summarize(output),
        "families": {
            f: summarize([r for r in output if r["family"] == f])
            for f in sorted({r["family"] for r in output})
        },
        "cohort": cohorts["sha256"],
        "rows": output,
    }
    save(OUT / "allowance-intervention" / (arm + ".json"), results)
    print(arm, results["all"])


def compare_training(arm, parent):
    folder = OUT / "allowance-intervention"
    paths = [folder / (name + ".json") for name in (parent, arm)]
    a, b = [read(p) for p in paths]
    if a["cohort"] != b["cohort"] or len(b["rows"]) != 224:
        raise ValueError("The intervention cohorts differ")
    statuses = Counter()
    changes = []
    for old, new in zip(a["rows"], b["rows"], strict=True):
        if (old["id"], old["group"], old["cap"]) != (
            new["id"],
            new["group"],
            new["cap"],
        ):
            raise ValueError("Misaligned interventions")
        if old["archived_short"] == new["archived_short"]:
            continue
        direction = "rescued" if new["archived_short"] else "spoiled"
        failed = old if direction == "rescued" else new
        if not failed["exact_token_replay"]:
            cause = "short_and_long_paths_diverged"
        elif not failed["truncated_capped"]:
            cause = "finished_in_original_allowance"
        elif failed["archived_long"]:
            cause = "extended_same_trajectory_to_correct"
        else:
            cause = "extension_still_failed"
        statuses[(direction, cause)] += 1
        changes.append(
            {
                "id": new["id"],
                "family": new["family"],
                "direction": direction,
                "failed_side": cause,
            }
        )
    save(
        folder / (arm + "-vs-" + parent + ".json"),
        {
            "inputs": {str(p): digest(p) for p in paths},
            "changes": changes,
            "accounting": {
                d: {k: n for (direction, k), n in statuses.items() if direction == d}
                for d in ("rescued", "spoiled")
            },
        },
    )
    print(arm, statuses)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--against")
    args = p.parse_args()
    audit(args.arm)
    if args.against:
        compare_training(args.arm, args.against)
