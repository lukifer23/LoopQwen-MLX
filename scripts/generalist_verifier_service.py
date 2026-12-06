"""Apply a learned verifier before grading, and compare every revision with its alternatives."""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from loopqwen.io import digest, read, save
from scripts.generalist_service_retry import CHOICES, FIRST, PUBLIC
from scripts.generalist_service_retry import DEST as RETRY
from scripts.generalist_verifier_features import READERS, allocation, authorized
from scripts.generalist_verifier_fit import load_features, release
from scripts.generalist_verifier_pairs import DEST


def recover(arm):
    import mlx.core as mx

    from loopqwen.store import Store
    from scripts.generalist_fit import STORE
    from scripts.middle_depth_budget import worker

    authorized()
    out = release(arm)
    fit = read(DEST / "fits" / (arm + ".json"))
    if fit["weights"] != digest(out):
        raise ValueError("Released verifier differs")
    line = "generalist/verification-" + arm
    with worker("eval", "recover-readout-" + arm, **allocation(arm, "eval")):
        published = mx.load(str(out))
        db = Store(root=STORE)
        try:
            records = []
            for gen in db.generations(line):
                with TemporaryDirectory() as tmp:
                    folder = Path(tmp) / "restore"
                    db.materialize(gen["manifest"], folder)
                    files = {p.name: digest(p) for p in folder.iterdir()}
                    if files != db.read_manifest(gen["manifest"])["files"]:
                        raise ValueError(gen["manifest"])
                    state = read(folder / "state.json")
                    epoch = state["epoch"]
                    if state["identity"] != fit["identity"] or gen["step"] != epoch:
                        raise ValueError("Wrong restored readout")
                    steps = {}
                    for k in published:
                        state_tensors = mx.load(
                            str(folder / (k + "-optimizer.safetensors"))
                        )
                        steps[k] = int(state_tensors["step"])
                        if steps[k] * 16 != epoch * fit["steps"]:
                            raise ValueError("Wrong restored optimizer horizon")
                        best = mx.load(str(folder / (k + ".safetensors")))["w"]
                        if epoch == 16 and not bool(mx.array_equal(best, published[k])):
                            raise ValueError(
                                "Release differs from the last saved projection"
                            )
                    records.append(
                        {
                            "epoch": epoch,
                            "optimizer_steps": steps,
                            "manifest": gen["manifest"],
                            "files": files,
                        }
                    )
        finally:
            db.close()
        if [r["epoch"] for r in records] != [16, 15]:
            raise ValueError("Missing penultimate complete optimizer")
        save(
            DEST / "verified-resume" / (arm + ".json"),
            {"release": digest(out), "generations": records},
        )


def infer(arm):
    import mlx.core as mx

    from scripts.middle_depth_budget import worker

    authorized()
    with worker("eval", "serve-readout-" + arm, **allocation(arm, "eval")):
        since = time.monotonic()
        out = release(arm)
        rec = read(DEST / "verified-resume" / (arm + ".json"))
        if rec["release"] != digest(out):
            raise ValueError("Unverified verifier release")
        weights = mx.load(str(out))
        rows, arrays = load_features(arm, "service")
        scored = {}
        if rows:
            residual = arrays["margin"] + arrays["features"] @ weights["residual"]
            cheap = arrays["cheap"] @ weights["shortcut"]
            for r, m, c in zip(rows, residual.tolist(), cheap.tolist(), strict=True):
                scored[r["id"]] = {"residual": m, "shortcut": c}
        decisions = []
        for path in sorted((CHOICES / arm).glob("*.json")):
            for r in read(path)["rows"]:
                key = r["id"]
                margins = scored.pop(key, None)
                if (margins is not None) != (r["reason"] == "checked"):
                    raise ValueError("Changed check eligibility")
                decisions.append(
                    {
                        "id": key,
                        "margins": margins,
                        **{
                            k: margins[k] > 0
                            if margins is not None
                            else r["completion_fallback"]
                            for k in ("residual", "shortcut")
                        },
                    }
                )
        if scored or [r["id"] for r in decisions] != [r["id"] for r in read(PUBLIC)]:
            raise ValueError("Incomplete public decisions")
        save(
            DEST / "choices" / (arm + ".json"),
            {
                "weights": digest(out),
                "public": digest(PUBLIC),
                "features": digest(DEST / "features" / arm / "service.json"),
                "seconds": time.monotonic() - since,
                "rows": decisions,
            },
        )


def grade(arm):
    from scripts.generalist_operand_results import paired_sources

    decisions = read(DEST / "choices" / (arm + ".json"))
    raw = read(RETRY / (arm + ".json"))
    rows = {r["id"]: r for r in raw["rows"]}
    lengths = {
        r["id"]: len(r["ids"])
        for p in sorted((FIRST / arm).glob("*.json"))
        for r in read(p)["rows"]
    }

    def values(switches):
        return {k: r["retry" if k in switches else "first"] for k, r in rows.items()}

    controls = {
        "first": values(set()),
        "self_check": values({k for k, r in rows.items() if r["checked_retry"]}),
    }
    base = read(RETRY / "base.json") if (RETRY / "base.json").is_file() else None
    if base:
        controls["checked_base"] = {
            r["id"]: r["retry" if r["checked_retry"] else "first"] for r in base["rows"]
        }
    reports = {}
    for k in ("residual", "shortcut"):
        switches = {r["id"] for r in decisions["rows"] if r[k]}
        v = values(switches)
        controls["longest_equal_quota"] = values(
            set(sorted(rows, key=lambda i: -lengths[i])[: len(switches)])
        )
        reports[k] = {
            "switches": len(switches),
            "comparisons": {
                name: {
                    measure: paired_sources([(v, c)], measure)
                    for measure in ("content", "finished_content", "exact")
                }
                for name, c in controls.items()
            },
        }
    inference = read(DEST / "features" / arm / "service.json")
    core = raw["service_seconds"]
    save(
        DEST / (arm + ".json"),
        {
            "arm": arm,
            "raw": digest(RETRY / (arm + ".json")),
            "choices": digest(DEST / "choices" / (arm + ".json")),
            "policies": reports,
            "opportunity": raw["oracle_ceiling"],
            "two_decodes_and_delivery_seconds": core["first"] + core["second_only"],
            "verifier_feature_block_seconds": inference["seconds"],
            "saved_feature_scoring_seconds": decisions["seconds"],
            "service_cost_scope": "Feature block clocks include both fresh serial prefills on every actual disagreement, host conversion, serialization and per-block guard checks. Model loading, input tokenization and the additional numerical qualification are charged in the separate native worker ledger.",
        },
    )
    print(
        arm,
        {
            k: r["comparisons"]["first"]["content"]["candidate"]
            for k, r in reports.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("recover", "infer", "grade"))
    cli.add_argument("arm", choices=READERS)
    a = cli.parse_args()
    {"recover": recover, "infer": infer, "grade": grade}[a.command](a.arm)
