"""Compare deterministic decisions from a clean rebuild, measuring fresh local CPU times."""

import subprocess
import sys
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER


def rebuild(checkout, repo, commit, env, costs):
    root = FOLDER / "agreement"
    names = subprocess.check_output(
        ["git", "ls-tree", "--name-only", commit + ":" + str(root / "exhibits")],
        cwd=repo,
        text=True,
    ).splitlines()
    if not names:
        raise ValueError("No published reader outcomes")
    decisions = {}

    def run(stage, *args):
        start = time.monotonic()
        subprocess.run(
            [sys.executable, "-m", "scripts.generalist_" + stage, *args],
            cwd=checkout,
            env=env,
            capture_output=True,
            check=True,
        )
        costs[" ".join((stage, *args))] = time.monotonic() - start

    def records(path):
        return [read(d / path) for d in (repo, checkout)]

    for name in names:
        arm = Path(name).stem
        prepared = FOLDER / "exhibits" / name
        path = root / "exhibits" / name
        if (checkout / path).exists() or (checkout / prepared).exists():
            raise ValueError("Reconstruction started with graded replies")
        run("calculator_results", "exhibits", "--arm", arm)
        old, new = records(prepared)
        for d in (old, new):
            d.pop("cpu_delivery_seconds")
            d.pop("service_plus_delivery_seconds")
        if old != new:
            raise ValueError("Direct native answers changed: " + arm)
        run("exhibit_agreement", arm)
        old, new = records(path)
        for d, where in zip((old, new), (repo, checkout), strict=True):
            for inp, sha in d["inputs"].items():
                if digest(where / inp) != sha:
                    raise ValueError("Changed recorded dependency: " + inp)
            for dependency in (prepared, FOLDER / "heading-alignment-development.json"):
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
        decisions[arm] = len(new["rows"])
        for stage, child in (
            ("exhibit_plan_effects", "plan-effects"),
            ("exhibit_switches", "switches"),
        ):
            run(stage, arm)
            old, new = records(root / child / "exhibits" / name)
            for d, where in zip((old, new), (repo, checkout), strict=True):
                if d.pop("source") != digest(where / path):
                    raise ValueError("Different native parent")
            if old != new:
                raise ValueError("Different diagnosis: " + stage)
    figure = Path("paper/generalist/generated-programs.pdf")
    (checkout / figure).parent.mkdir(exist_ok=True, parents=True)
    run("exhibit_figure", "--generated-programs")
    if digest(checkout / figure) != digest(repo / figure):
        raise ValueError("Different paper figure")
    save(
        root / "clean-results.json",
        {
            "commit": commit,
            "native_requests_by_actor": decisions,
            "figure": digest(figure),
            "seconds": costs,
            "scope": "Fresh sparse checkout. Rebuilt the input corpora and both retrieval readers from pinned sources, then supplied only the frozen native generations. Reconstructed every native score, model proposal, evidence choice, grouped effect, matched switch and plotted value. CPU timing observations differ between runs.",
        },
    )
    print("Verified", decisions, "and the program intervention figure")
