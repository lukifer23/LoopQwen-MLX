"""Regenerate numerical headlines and four figures from a disposable clean Git checkout."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from loopqwen.io import digest, save
from scripts.procedure_layout import OUT

ROOT = Path(__file__).resolve().parents[1]


def run():
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp) / "checkout"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--local",
                "--shared",
                "--no-checkout",
                str(ROOT),
                checkout,
            ],
            check=True,
        )

        def git(*args):
            subprocess.run(
                ["git", *args], cwd=checkout, check=True, capture_output=True
            )

        git(
            "sparse-checkout",
            "set",
            "scripts",
            "loopqwen",
            "research/diagnostics/procedure",
            "research/diagnostics/routing-successor",
            "docs/measurements/procedure",
            "docs/measurements/routing-successor",
            "paper/procedure",
        )
        git("checkout", "--detach", commit)
        env = dict(
            os.environ, PYTHONPATH=str(checkout), MPLCONFIGDIR=str(Path(tmp) / "mpl")
        )
        for module in (
            "procedure_routing",
            "procedure_report",
            "procedure_rule_checks",
            "procedure_outcomes",
            "procedure_primary_table",
            "procedure_frontier",
        ):
            subprocess.run(
                [sys.executable, "-m", "scripts." + module],
                cwd=checkout,
                env=env,
                check=True,
                capture_output=True,
            )
        files = [
            OUT / (name + ".json")
            for name in (
                "archived-selector",
                "decision-results",
                "schedule-matrices",
                "confirmation-results",
                "bank-results",
                "rule-behavior",
                "outcomes",
                "capability",
                "frontier",
            )
        ]
        files.extend(
            Path("paper/procedure") / (name + ".pdf")
            for name in ("crossings", "rescues", "interventions", "frontier")
        )
        files.append(Path("paper/procedure/confirmation.typ"))
        checks = {str(p): digest(checkout / p) for p in files}
        for p, sha in checks.items():
            if digest(ROOT / p) != sha:
                raise ValueError(f"clean report differs at {p}")
        save(
            ROOT / OUT / "clean-reproduction.json",
            dict(commit=commit, files=checks, local_model_files_supplied=False),
        )
        print(commit, len(files), "bitwise-matching outputs")


if __name__ == "__main__":
    run()
