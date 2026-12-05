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


def live(cli):
    from loopqwen.worker import child_lease
    from scripts.generalist_calculator_results import correct
    from scripts.generalist_document_install import install
    from scripts.generalist_fit import BUDGET, OUT, RELEASE
    from scripts.middle_depth_budget import worker

    cli = cli.resolve()
    if not cli.is_file():
        install(cli.parents[2], manifest=FOLDER / "agreement/install.json")
    weights = (RELEASE / (PARENT.removesuffix("-q8") + ".safetensors")).resolve()
    [wheel] = cli.parents[2].glob("*.whl")
    identity = {
        "wheel": digest(wheel),
        "weights": digest(weights),
        "index": digest(INDEX),
        "requests": digest(REQUESTS),
    }
    if identity["wheel"] != read(FOLDER / "agreement/install.json")["wheel"]:
        raise ValueError("Different frozen wheel")
    dest = FOLDER / "agreement/live-cli.json"
    if dest.is_file():
        old = read(dest)
        if old["identity"] != identity or len(old["replies"]) != 8:
            raise ValueError("Different live service experiment")
        return
    panel = read(REQUESTS)
    gold = {r["id"]: r for r in read(FOLDER / "exhibits" / (PARENT + ".json"))["rows"]}
    rows = []
    commands = []
    with (
        tempfile.TemporaryDirectory() as tmp,
        worker(
            "eval",
            "generalist-installed-exhibit-grounded",
            root=OUT,
            budgets=BUDGET,
            group_budget=("generalist-installed-exhibit-grounded", 90),
        ) as guard,
    ):
        t = Path(tmp)
        child = child_lease()
        child["env"].pop("PYTHONPATH", None)
        child["env"]["HF_HUB_OFFLINE"] = "1"

        def call(*args):
            start = time.perf_counter()
            p = subprocess.run(
                [cli, "procedure", "--store", t / "store", *args],
                cwd=t,
                text=True,
                capture_output=True,
                check=True,
                timeout=55,
                **child,
            )
            commands.append(
                {"args": [str(a) for a in args], "seconds": time.perf_counter() - start}
            )
            guard()
            return json.loads(p.stdout)

        for issuer in ("VLO", "HOLX"):
            cases = [q for q in panel if q["id"].partition("/")[0] == issuer]
            if len(cases) != 4:
                raise ValueError("Expected one company per example")
            editions = []
            docs = [q["prompt"].rsplit("\n\n", 1) for q in cases]
            if (
                docs[0][0] != docs[1][0]
                or docs[2][0] != docs[3][0]
                or docs[0][0] == docs[2][0]
            ):
                raise ValueError("Changed public evidence fork")
            for i in (0, 2):
                path = t / "exhibit.txt"
                path.write_text(docs[i][0])
                editions.append(
                    call("revise", path, "--parent", editions[0]["revision"])
                    if editions
                    else call("ingest", path)
                )
            path.write_text("Another report occupies the same pathname.")
            for j in (0, 1):
                if docs[j][1] != docs[j + 2][1]:
                    raise ValueError("Question changed")
                pair = call(
                    "compare",
                    *(v["revision"] for v in editions),
                    docs[j][1],
                    "--reader",
                    "exhibit-grounded",
                    "--example-index",
                    INDEX.resolve(),
                    "--weights",
                    weights,
                    "--max-tokens",
                    "192",
                )
                for e, (reply, edition) in enumerate(zip(pair, editions, strict=True)):
                    key = cases[2 * e + j]["id"]
                    if (
                        reply["revision"] != edition["revision"]
                        or reply["index_sha256"] != identity["index"]
                        or reply["model_invoked"] != (j == 0)
                    ):
                        raise ValueError(key)
                    if j == 0 and reply["generation"]["release"] != identity["weights"]:
                        raise ValueError("Different native weights")
                    rows.append(
                        {
                            "id": key,
                            "expected": gold[key]["gold"],
                            "correct": correct(
                                reply["answer"], gold[key]["gold"], j == 0
                            ),
                            "reply": reply,
                        }
                    )
    save(
        dest,
        {
            "identity": identity,
            "commands": commands,
            "replies": rows,
            "scope": "Illustrative examples deliberately selected from opposing recorded parent outcomes. Fresh installed CLI, two immutable source versions per company and exact named-cell fast path.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cli",
        type=Path,
        default=Path("outputs/generalist-exhibit-grounded/env/bin/loopqwen"),
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Run fresh native deliveries on the Valero and Hologic counterexamples.",
    )
    args = p.parse_args()
    live(args.cli) if args.live else verify(args.cli)
