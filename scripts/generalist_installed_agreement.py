"""Verify the installed selector on native replies and through the named-cell document CLI."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import REQUESTS
from scripts.generalist_calculator_results import FOLDER, PARENT
from scripts.generalist_exhibit_retrieval import INDEX

CODE = """import json,sys
from pathlib import Path
from loopqwen.exhibit_agreement import decide
from loopqwen.exhibit_retrieval import open_index
from loopqwen.generalist_calculator import deliver
import loopqwen
if not Path(loopqwen.__file__).is_relative_to(Path(sys.prefix)): raise ValueError('Outside installed environment')
with open_index(Path(sys.argv[1])) as db:
    for line in sys.stdin:
        case=json.loads(line); r=case['generated']
        action=deliver(r['visible'],finished=not r['capped'])
        d=decide(db,case['prompt'],r,action)
        print(json.dumps({'id':case['id'], **d}))
"""


def verify(cli):
    cli = cli.resolve()
    [wheel] = cli.parents[2].glob("*.whl")
    receipt = read(FOLDER / "agreement/install.json")
    if digest(wheel) != receipt["wheel"]:
        raise ValueError("Wrong installed release")
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    public = read(REQUESTS)
    result = {
        "wheel": digest(wheel),
        "index": digest(INDEX),
        "cohort": digest(REQUESTS),
        "actors": {},
    }
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)

        def command(*args):
            return json.loads(
                subprocess.check_output(
                    [cli, "procedure", "--store", root / "states", *args],
                    cwd=root,
                    env=env,
                    text=True,
                )
            )

        doc, question = public[1]["prompt"].rsplit("\n\n", 1)
        other, second = public[3]["prompt"].rsplit("\n\n", 1)
        if doc == other or second != question:
            raise ValueError("Different document intervention")
        source = root / "exhibit.txt"
        source.write_text(doc)
        a = command("ingest", source)
        source.write_text(other)
        b = command("revise", source, "--parent", a["revision"])
        source.write_text("Unrelated file.")
        pair = command(
            "compare",
            a["revision"],
            b["revision"],
            question,
            "--reader",
            "exhibit-grounded",
            "--example-index",
            INDEX.resolve(),
        )
        control = read(FOLDER / "agreement/exhibits" / (PARENT + ".json"))["rows"]
        for out, fork, edition in zip(pair, (1, 3), (a, b), strict=True):
            if (
                out["revision"] != edition["revision"]
                or out["model_invoked"]
                or out["answer"] != control[fork]["choices"]["grounded"]
            ):
                raise ValueError("Normal installed named-cell delivery differs")
        result["named_cell_revisions"] = pair
        for arm in ("base", PARENT):
            report = FOLDER / "agreement/exhibits" / (arm + ".json")
            scored = read(FOLDER / "exhibits" / (arm + ".json"))
            raw = []
            for k, v in sorted(scored["raw"].items()):
                p = Path(k)
                if digest(p) != v:
                    raise ValueError(k)
                raw.extend(read(p)["rows"])
            cases = []
            for q, r in zip(public, raw, strict=True):
                if q["id"] != r["id"]:
                    raise ValueError(q["id"])
                cases.append(
                    json.dumps(
                        {
                            "id": q["id"],
                            "prompt": q["prompt"],
                            "generated": {
                                k: r[k] for k in ("text", "visible", "capped")
                            },
                        }
                    )
                )
            begin = time.perf_counter()
            run = subprocess.run(
                [cli.with_name("python"), "-I", "-c", CODE, INDEX.resolve()],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                check=True,
                input="\n".join(cases) + "\n",
            )
            elapsed = time.perf_counter() - begin
            checked = 0
            for item, line in zip(
                read(report)["rows"], run.stdout.splitlines(), strict=True
            ):
                replay = json.loads(line)
                for key, value in replay.items():
                    if not key.endswith("_ns") and item[key] != value:
                        raise ValueError((arm, item["id"], key))
                checked += 1
            result["actors"][arm] = {
                "verified_all_public_fields": checked,
                "report": digest(report),
                "process_seconds": elapsed,
            }
    result["scope"] = (
        "Fresh isolated installed processes. Actual native generated strings replayed from frozen batches. Both named-cell queries run through the installed versioned CLI. Original native timing is recorded in each actor report."
    )
    save(FOLDER / "agreement/installed.json", result)
    print({k: v["verified_all_public_fields"] for k, v in result["actors"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cli",
        type=Path,
        default=Path("outputs/generalist-exhibit-grounded/env/bin/loopqwen"),
    )
    verify(p.parse_args().cli)
