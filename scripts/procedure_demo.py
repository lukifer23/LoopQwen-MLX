"""Run the installed binary from an empty working directory, with immutable revisions."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from loopqwen.io import save
from scripts.procedure_transfer import git_world

ROOT = Path(__file__).resolve().parents[1]


def main(binary, output=ROOT / "docs/measurements/procedure/installed-demo.json"):
    binary = Path(binary).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        command = [str(binary), "procedure", "--store", str(root / "editions")]

        def run(*args):
            return json.loads(
                subprocess.check_output(
                    command + list(map(str, args)), cwd=tmp, text=True
                )
            )

        signal = run("ingest", ROOT / "examples/procedure/signal-book.txt")
        next_signal = run(
            "revise",
            ROOT / "examples/procedure/revised-signal-book.txt",
            "--parent",
            signal["revision"],
        )
        route = {}
        for start in ("A", "B"):
            query = f"Start at {start}. Apply bell then whistle. Where do you finish?"
            route[start] = run(
                "compare", signal["revision"], next_signal["revision"], query
            )
        if [[r["result"]["value"] for r in route[k]] for k in ("A", "B")] != [
            ["A", "D"],
            ["B", "B"],
        ]:
            raise ValueError("four-state local procedure")
        first = run("ingest", ROOT / "examples/procedure/policy.txt")
        revised = run(
            "revise",
            ROOT / "examples/procedure/revised-policy.txt",
            "--parent",
            first["revision"],
        )
        paired = {
            s: run(
                "compare",
                first["revision"],
                revised["revision"],
                f"Store {s}, offer 14,500 dollars",
            )
            for s in ("Ash", "Birch")
        }
        own = run("ask", revised["revision"], "Store Ash, offer 1430000 cents")
        unsupported = run("ask", revised["revision"], "When does the carrier depart?")
        if (
            [p["result"]["cap_cents"] for p in paired["Ash"]] != [1470000, 1430000]
            or [p["result"]["action"] for p in paired["Ash"]] != ["accept", "decline"]
            or [p["result"]["action"] for p in paired["Birch"]] != ["accept", "accept"]
            or own["result"]["margin_cents"] != 0
            or unsupported["status"] != "unsupported"
        ):
            raise ValueError("installed policy demo failed")
        repo = root / "real-git"
        repo.mkdir()
        git = git_world(repo, 77)
        for row in git["rows"]:
            rev, operand = row["query"].split("^")
            rank, path = operand.split(":")
            receipt = run("git-parent", repo, rev, rank, path)
            if receipt["content"].strip() != row["reference"]:
                raise ValueError("installed Git-parent answer differs")
            row["installed"] = receipt
        save(
            output,
            dict(
                signal_book=route,
                first=first,
                revised=revised,
                paired=paired,
                independent_offer=own,
                unsupported=unsupported,
                git=git,
            ),
        )
        print(
            "Ash:",
            [x["result"]["action"] for x in paired["Ash"]],
            "; Birch:",
            [x["result"]["action"] for x in paired["Birch"]],
        )
        print(
            "Unanswerable:",
            unsupported["status"],
            "; Git revision queries:",
            len(git["rows"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, default=ROOT / ".venv/bin/loopqwen")
    p.add_argument("--output", type=Path, default=ROOT / "docs/measurements/procedure/installed-demo.json")
    main(**vars(p.parse_args()))
