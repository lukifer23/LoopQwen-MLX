"""Rebuild the generalist service tables and combined weights from recorded native outputs."""

import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT, ROOT


def rebuild(checkout, repo, env, commit, setup_costs):
    expected = {}
    timings = []

    def run(stage, *args):
        cmd = [sys.executable, "-m", "scripts.generalist_" + stage, *args]
        start = time.monotonic()
        proc = subprocess.run(
            cmd, cwd=checkout, env=env, text=True, capture_output=True, check=False
        )
        if proc.returncode:
            raise RuntimeError(f"{cmd}: {proc.stderr[-2200:]}")
        timings.append(
            {"stage": stage, "arguments": args, "seconds": time.monotonic() - start}
        )

    def verify(path):
        if digest(checkout / path) != digest(repo / path):
            raise ValueError(f"Rebuilt output differs: {path}")
        expected[str(path)] = digest(repo / path)

    for path in [Path("data/generalist/development.json")]:
        if (checkout / path).is_symlink() or digest(checkout / path) != read(
            ROOT / "panels.json"
        )["splits"]["development"]["sha256"]:
            raise ValueError("Development cohort was not independently reconstructed")
        expected[str(path)] = digest(checkout / path)
    # The isolated scorer supplies dependencies. Its inputs, script and results are from the clean tree.
    scorer = Path("data/standard-five/env")
    (checkout / scorer).parent.mkdir(exist_ok=True, parents=True)
    (checkout / scorer).symlink_to(repo / scorer, target_is_directory=True)
    versions = json.loads(
        subprocess.check_output(
            [
                str(checkout / scorer / "bin/python"),
                "-I",
                "-c",
                "import importlib.metadata as m,json;print(json.dumps({p:m.version(p) for p in ['lm_eval','langdetect','immutabledict']}))",
            ],
            text=True,
            cwd=checkout,
        )
    )
    actors = (
        "base",
        "base-q8",
        "instruct-q4",
        "average-seed-3072-q8",
        "preference-12031-2048-q8",
        "revision-contrast-12031-2048-q8",
        "procedure-transfer-12031-q8",
    )
    for mode, models in (
        ("thinking", actors),
        ("thinking-long", (actors[0], actors[4], actors[5])),
    ):
        for arm in models:
            for stage, path in (
                (
                    "score",
                    OUT / "scores/development" / mode / "batch-8" / (arm + ".json"),
                ),
                ("content", OUT / "content/development" / mode / (arm + ".json")),
            ):
                if (checkout / path).exists():
                    raise ValueError(
                        f"Reproduction started with existing graded outputs: {path}"
                    )
                run(stage, arm, "development", "--protocol", mode)
                verify(path)
        for arm, control in (
            [(a, "base") for a in models if a != "base"]
            + [(actors[5], actors[4])]
            + (
                [(actors[6], actors[4]), (actors[4], actors[2]), (actors[4], actors[1])]
                if mode == "thinking"
                else []
            )
        ):
            run("compare", arm, "development", "--protocol", mode, "--control", control)
            name = arm if control == "base" else arm + "-vs-" + control
            verify(OUT / "comparison/development" / mode / (name + ".json"))
    for actor in (actors[4], actors[5]):
        args = ("--against", actors[4]) if actor == actors[5] else ()
        run("allowance", actor, *args)
        verify(OUT / "allowance-intervention" / (actor + ".json"))
    verify(OUT / "allowance-intervention" / (actors[5] + "-vs-" + actors[4] + ".json"))
    paths = [
        p
        for folder, name in (
            ("generalist", "preference-12031-2048"),
            ("procedure-p1", "rules-k1"),
            ("routing-successor", "k1"),
        )
        for p in [
            Path("adapters") / folder / (name + ".safetensors"),
            Path("adapters")
            / folder
            / ("release.json" if folder == "routing-successor" else name + ".json"),
        ]
    ]
    # Checkout only these public weight blobs; the combined model is rebuilt from scratch.
    subprocess.run(
        [
            "git",
            "checkout",
            "--ignore-skip-worktree-bits",
            "HEAD",
            "--",
            *map(str, paths),
        ],
        cwd=checkout,
        capture_output=True,
        check=True,
    )
    run("procedure_transfer", "cohort")
    verify(ROOT / "procedure-transfer-worlds.json")
    run("procedure_transfer", "merge")
    verify(Path("adapters/generalist/procedure-transfer-12031.safetensors"))
    verify(Path("adapters/generalist/procedure-transfer-12031.json"))
    for step, filename in (
        ("report", "result.json"),
        ("first-station", "first-station.json"),
    ):
        run("procedure_evaluation", step)
        verify(OUT / "procedure-transfer" / filename)
    figure = Path("paper/generalist/practical-readers.pdf")
    (checkout / figure).parent.mkdir(exist_ok=True, parents=True)
    run("figure", "practical", str(figure))
    verify(figure)
    save(
        OUT / "clean-development-results.json",
        {
            "commit": commit,
            "score_environment": versions,
            "ordinary_parents": {str(p): digest(repo / p) for p in paths},
            "rebuilt": expected,
            "commands": [*setup_costs, *timings],
            "matplotlib": importlib.metadata.version("matplotlib"),
            "scope": "Clean sparse checkout, individually pinned source bytes and local tokenizer, shared external scorer dependencies, committed raw native decisions and three parent weight files. Recomputed ten 224-request scores and content screens, paired effects, rulebook worlds, the 18.7 MB combined delta, 192-world transfer results and the plotted six-reader PDF. Stored native timings are replayed from the original hardware records.",
        },
    )
    print("Verified", len(expected), "reconstructed artifacts")
