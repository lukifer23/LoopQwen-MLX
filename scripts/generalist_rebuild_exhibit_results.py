"""Compare deterministic decisions from a clean rebuild, measuring fresh local CPU times."""

import subprocess
import sys
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER


def rebuild(checkout, repo, commit, env, costs):
    root = FOLDER / "agreement"
    decisions = {}

    def run(stage, *args):
        start = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-m", "scripts.generalist_" + stage, *args],
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(f"{stage} failed: {result.stderr[-2400:]}")
        costs[" ".join((stage, *args))] = time.monotonic() - start

    def records(path):
        return [read(d / path) for d in (repo, checkout)]

    def compare(name, split, transfer):
        options = ["--transfer"] if transfer else []
        arm = Path(name).stem
        prepared = FOLDER / split / name
        path = root / split / name
        if (checkout / path).exists() or (checkout / prepared).exists():
            raise ValueError("Reconstruction started with graded replies")
        run("calculator_results", "transfer" if transfer else "exhibits", "--arm", arm)
        old, new = records(prepared)
        for d in (old, new):
            d.pop("cpu_delivery_seconds")
            d.pop("service_plus_delivery_seconds")
        if old != new:
            raise ValueError("Direct native answers changed: " + arm)
        run("exhibit_agreement", arm, *options)
        old, new = records(path)
        for d, where in zip((old, new), (repo, checkout), strict=True):
            for inp, sha in d["inputs"].items():
                if digest(where / inp) != sha:
                    raise ValueError("Changed recorded dependency: " + inp)
            for dependency in (
                prepared,
                FOLDER
                / (
                    "heading-alignment-transfer.json"
                    if transfer
                    else "heading-alignment-development.json"
                ),
            ):
                del d["inputs"][str(dependency)]
            if (
                d["cost"]["index_bytes"]
                != (where / "data/generalist/exhibit-examples.sqlite").stat().st_size
            ):
                raise ValueError("Different index size")
            for r in d["rows"]:
                r.pop("decision_ns")
                r.pop("retrieval_ns")
            d.pop("cost")
        if old != new:
            raise ValueError("Policy, provenance or outcome changed: " + arm)
        decisions[split][arm] = len(new["rows"])
        for stage, child in (
            ("exhibit_plan_effects", "plan-effects"),
            ("exhibit_switches", "switches"),
        ):
            run(stage, arm, *options)
            old, new = records(root / child / split / name)
            for d, where in zip((old, new), (repo, checkout), strict=True):
                if d.pop("source") != digest(where / path):
                    raise ValueError("Different native parent")
            if old != new:
                raise ValueError("Different diagnosis: " + stage)

    from scripts.generalist_calculator_results import ACTORS

    for split in ("exhibits", "calculator-tatqa"):
        decisions[split] = {}
        for arm in ACTORS:
            compare(arm + ".json", split, split == "calculator-tatqa")
    figure = Path("paper/generalist/generated-programs.pdf")
    (checkout / figure).parent.mkdir(exist_ok=True, parents=True)
    run("exhibit_figure", "--generated-programs")
    if digest(checkout / figure) != digest(repo / figure):
        raise ValueError("Different paper figure")
    trained = figure.with_name("calculator-training.pdf")
    run("exhibit_figure", "--trained-calculator")
    if digest(checkout / trained) != digest(repo / trained):
        raise ValueError("Different fitted program figure")
    save(
        root / "clean-results.json",
        {
            "commit": commit,
            "native_requests_by_actor": decisions,
            "figures": {str(p): digest(p) for p in (figure, trained)},
            "seconds": costs,
            "scope": "Fresh sparse checkout. Rebuilt the input corpora and both retrieval readers from pinned sources, then supplied only the frozen native generations. Reconstructed every native score, model proposal, evidence choice, grouped effect, matched switch and plotted value. CPU timing observations differ between runs.",
        },
    )
    print("Verified", decisions, "and the program intervention figure")
