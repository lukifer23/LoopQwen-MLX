"""Restore prior native plans and verify every eligible amendment in an isolated CLI."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_revision_service import (
    ARM,
    DEST,
    INDEX,
    PANEL,
    RELEASE,
    SPLIT,
    TRANSFER,
    installed,
)

WRITE = """
import json,sys
from pathlib import Path
from loopqwen import revision_calculation as c
if not Path(c.__file__).is_relative_to(Path(sys.prefix)):
    raise ValueError('Unexpected producer environment')
for raw in sys.stdin:
    item=json.loads(raw)
    c.store(Path(sys.argv[1]),item['key'],item['steps'])
"""


def verify():
    cli = installed() / "env/bin/loopqwen"
    weights = (RELEASE / (ARM.removesuffix("-q8") + ".safetensors")).resolve()
    names = {}
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    for split, file in (("exhibits", PANEL), (SPLIT, TRANSFER)):
        score = read(DEST / split / (ARM + ".json"))
        targets = {r["id"]: r for r in score["rows"] if r["reuse"]}
        native = read(DEST.parent / "agreement" / split / (ARM + ".json"))
        native = {r["id"]: r for r in native["rows"]}
        answers = []
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)

            def command(*args):
                return json.loads(
                    subprocess.check_output(
                        [cli, "procedure", "--store", tmp / "source", *args],
                        cwd=tmp,
                        env=env,
                        text=True,
                    )
                )

            pending = []
            for w in read(file)["worlds"]:
                amended = w["id"] + "/1/0"
                if amended not in targets:
                    continue
                path = tmp / "exhibit.txt"
                original, q = w["forks"][0]["prompt"].rsplit("\n\n", 1)
                path.write_text(original)
                before = command("ingest", path)["revision"]
                doc, q2 = w["forks"][2]["prompt"].rsplit("\n\n", 1)
                path.write_text(doc)
                after = command("revise", path, "--parent", before)["revision"]
                if q2 != q or after != targets[amended]["revision"]:
                    raise ValueError("Wrong public fork")
                pending.append(
                    (
                        dict(
                            key=dict(
                                version=1,
                                revision=before,
                                question=q,
                                model=digest(weights),
                                index=digest(INDEX),
                                cap=192,
                            ),
                            steps=native[w["id"] + "/0/0"]["native_plan"]["steps"],
                        ),
                        amended,
                        after,
                        q,
                    )
                )
            (tmp / "exhibit.txt").write_text(
                "Different material now occupies the original filename."
            )
            subprocess.run(
                [cli.parent / "python", "-I", "-c", WRITE, tmp / "cache"],
                input="".join(json.dumps(row[0]) + "\n" for row in pending),
                text=True,
                check=True,
                cwd=tmp,
                env=env,
            )
            for _, identifier, rev, q in pending:
                out = command(
                    "ask",
                    rev,
                    q,
                    "--reader",
                    "exhibit-grounded",
                    "--example-index",
                    INDEX.resolve(),
                    "--weights",
                    weights,
                    "--calculation-cache",
                    tmp / "cache",
                )
                if (
                    out["model_invoked"]
                    or out["answer"] != targets[identifier]["answer"]
                    or out["method"] != "revised-calculation"
                ):
                    raise ValueError(identifier)
                answers.append(
                    dict(
                        id=identifier,
                        answer=out["answer"],
                        source=rev,
                        cache_bytes=out["parent_cache_bytes"],
                        steps=out["evidence"]["steps"],
                        correct=targets[identifier]["correct"],
                    )
                )
        names[split] = answers
    save(
        DEST / "installed-restores.json",
        dict(
            wheel=read(DEST / "install.json")["wheel"],
            outcomes=names,
            scope="Eligible revisions only. Isolated producer persisted prior real native plans. A fresh installed CLI restored each one from disk after the input filename was overwritten.",
        ),
    )
    print({s: len(v) for s, v in names.items()})


if __name__ == "__main__":
    verify()
