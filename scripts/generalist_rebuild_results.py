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
    parent = "preference-12031-2048-q8"
    replica = "preference-28019-2048-q8"
    contrast = "revision-contrast-12031-2048-q8"
    preserve = "revision-preserve-12031-2048-q8"
    practical = OUT / "practical-direct/frontier.json"
    larger_reader_complete = (
        subprocess.run(
            ["git", "cat-file", "-e", commit + ":" + str(practical)],
            cwd=repo,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    transfer = "procedure-transfer-12031-q8"
    exact = "procedure-exact-12031-q8"
    complete_rank = (repo / OUT / "procedure-transfer/exact-result.json").is_file()
    complete_direct = (repo / OUT / "revision-campaign/native-direct.json").is_file()
    actors = [
        "base",
        "base-q8",
        "instruct-q4",
        "average-seed-3072-q8",
        parent,
        contrast,
        preserve,
        transfer,
    ]
    if complete_rank:
        actors.append(exact)
    panels = {"thinking": actors, "thinking-long": ["base", parent, contrast, preserve]}
    if complete_direct:
        panels["native-direct"] = ["base", "instruct-q4", parent]
    if larger_reader_complete:
        panels["thinking"].extend(("base-q4", "strong-q4"))
        panels["native-direct"].append("strong-q4")
    matched = {}
    for mode in ("thinking", "thinking-long"):
        folder = OUT / "comparison/development" / mode
        frozen = subprocess.check_output(
            ["git", "ls-tree", "--name-only", commit + ":" + str(folder)],
            cwd=repo,
            text=True,
        ).splitlines()
        # A frozen comparison, including its complete control and candidate,
        # is the enrollment unit. A partly written native batch is insufficient.
        matched[mode] = []
        for name in frozen:
            stem = Path(name).stem
            if not stem.startswith(("trajectory-", "grounded-")):
                continue
            arm, _, control = stem.partition("-vs-")
            if not arm.endswith("-q8") or (control and not control.endswith("-q8")):
                continue
            for reader in (arm, control):
                if reader and reader not in panels[mode]:
                    panels[mode].append(reader)
            if control:
                matched[mode].append((arm, control))
        joined = OUT / "replication" / mode / (parent + "-and-" + replica + ".json")
        if (repo / joined).is_file() and replica not in panels[mode]:
            panels[mode].append(replica)
    for mode, models in panels.items():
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
        pairs = [(a, "base") for a in models if a != "base"]
        if mode == "native-direct":
            pairs.append((parent, "instruct-q4"))
            if larger_reader_complete:
                pairs.extend([("strong-q4", parent), (parent, "strong-q4")])
        else:
            pairs.extend([(contrast, parent), (preserve, parent), (contrast, preserve)])
        if mode == "thinking":
            pairs.extend(
                [(transfer, parent), (parent, "instruct-q4"), (parent, "base-q8")]
            )
            if complete_rank:
                pairs.extend([(exact, parent), (exact, transfer)])
        if replica in models:
            pairs.append((replica, parent))
            if mode == "thinking":
                pairs.append((replica, "base-q8"))
        pairs.extend(matched.get(mode, []))
        for arm, control in dict.fromkeys(pairs):
            run("compare", arm, "development", "--protocol", mode, "--control", control)
            name = arm if control == "base" else arm + "-vs-" + control
            verify(OUT / "comparison/development" / mode / (name + ".json"))
        if replica in models:
            stem = parent + "-and-" + replica
            run("seed_comparison", parent, replica, "--protocol", mode)
            verify(OUT / "replication" / mode / (stem + ".json"))
            sensitivity = (
                OUT / "replication" / mode / (stem + "-source-disjoint-lineages.json")
            )
            if (repo / sensitivity).is_file():
                subprocess.run(
                    [
                        "git",
                        "checkout",
                        "--ignore-skip-worktree-bits",
                        "HEAD",
                        "--",
                        str(OUT / "source-exposure.json"),
                    ],
                    cwd=checkout,
                    check=True,
                    capture_output=True,
                )
                run(
                    "seed_comparison",
                    parent,
                    replica,
                    "--protocol",
                    mode,
                    "--lineage-sensitivity",
                )
                verify(sensitivity)
        if mode == "native-direct":
            for arm in models:
                run(
                    "compare",
                    arm,
                    "development",
                    "--protocol",
                    mode,
                    "--control",
                    arm,
                    "--control-protocol",
                    "thinking",
                )
                name = arm if arm == "base" else arm + "-vs-" + arm
                verify(
                    OUT / "comparison/development" / mode / (name + "-vs-thinking.json")
                )
    if complete_direct:
        for control in ("base", "instruct-q4"):
            run(
                "compare",
                parent,
                "development",
                "--control",
                control,
                "--control-protocol",
                "native-direct",
            )
            name = parent if control == "base" else parent + "-vs-" + control
            verify(
                OUT
                / "comparison/development/thinking"
                / (name + "-vs-native-direct.json")
            )
    if larger_reader_complete:
        run("practical_direct", "--frontier-only")
        verify(practical)
        verify(
            OUT
            / "comparison/development/thinking"
            / (parent + "-vs-strong-q4-vs-native-direct.json")
        )
    for actor in (parent, contrast, preserve):
        args = ("--against", parent) if actor != parent else ()
        run("allowance", actor, *args)
        verify(OUT / "allowance-intervention" / (actor + ".json"))
        if actor != parent:
            verify(OUT / "allowance-intervention" / (actor + "-vs-" + parent + ".json"))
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
    run("rule_overlap")
    for name in ("training-overlap.json", "training-lookup-index.json"):
        verify(OUT / "procedure-transfer" / name)
    if complete_rank:
        run("procedure_exact", "merge")
        for suffix in (".json", ".safetensors"):
            verify(Path("adapters/generalist") / (exact.removesuffix("-q8") + suffix))
        run("procedure_evaluation", "report-exact")
        verify(OUT / "procedure-transfer/exact-result.json")
    figure = Path("paper/generalist/practical-readers.pdf")
    (checkout / figure).parent.mkdir(exist_ok=True, parents=True)
    run("figure", "practical", str(figure))
    verify(figure)
    if ("trajectory-full-12031-512-q8", "trajectory-answer-12031-512-q8") in matched[
        "thinking"
    ]:
        figure = figure.with_name("trajectory-512-objectives.pdf")
        run("figure", "trajectory-512-objectives", str(figure))
        verify(figure)
    grounded = OUT / "grounded-work/outcomes-512-thinking.json"
    if (
        subprocess.run(
            ["git", "cat-file", "-e", commit + ":" + str(grounded)],
            cwd=repo,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    ):
        receipts = [
            folder / f"{tag}-12031-{n}.json"
            for tag, folder in (
                ("trajectory-full", OUT / "trajectory-fit"),
                ("trajectory-answer", OUT / "trajectory-fit"),
                ("grounded", OUT / "grounded-work/fit"),
            )
            for n in (128, 256, 384, 512)
        ]
        subprocess.run(
            [
                "git",
                "checkout",
                "--ignore-skip-worktree-bits",
                "HEAD",
                "--",
                str(OUT / "source-exposure.json"),
                str(OUT / "grounded-work/qualification.json"),
                *map(str, receipts),
            ],
            cwd=checkout,
            check=True,
            capture_output=True,
        )
        run("grounded_outcomes", "512", "thinking")
        verify(grounded)
        figure = figure.with_name("grounded-512-objectives.pdf")
        run("figure", "grounded-512-objectives", str(figure))
        verify(figure)
    extension = OUT / "trajectory-campaign"
    late = "trajectory-full-12031-2048-q8", "trajectory-answer-12031-2048-q8"
    if all(late in matched[budget] for budget in ("thinking", "thinking-long")):
        from scripts.generalist_coqa import SCORER

        # Only the optimizer receipts, worker ledger entries and publisher scorer are supplied.
        # All eight sets of model scores and visible answers above came from native batch records.
        fit = extension / "matched-2048-fit.json"
        raw_fit = read(repo / fit)["inputs"]
        subprocess.run(
            ["git", "checkout", "--ignore-skip-worktree-bits", "HEAD", "--", *raw_fit],
            cwd=checkout,
            check=True,
            capture_output=True,
        )
        for path, expected_sha in raw_fit.items():
            if digest(checkout / path) != expected_sha:
                raise ValueError("Training receipt differs: " + path)
        scorer_path = Path("data/generalist/coqa-evaluate-v1.0.py")
        if digest(repo / scorer_path) != SCORER["sha256"]:
            raise ValueError("Source scoring implementation changed")
        (checkout / scorer_path).symlink_to(repo / scorer_path)
        for budget in ("thinking", "thinking-long"):
            run("trajectory_extension", budget)
            verify(extension / ("extension-" + budget + ".json"))
            for update in (512, 2048):
                for mode in ("full", "answer"):
                    reader = f"trajectory-{mode}-12031-{update}-q8"
                    run("coqa", reader, "--protocol", budget)
                    verify(OUT / "coqa/development" / budget / (reader + ".json"))
        verify(fit)
        for mode in ("full", "answer"):
            run("training_or_decode", mode)
            verify(extension / ("training-or-decode-" + mode + ".json"))
        run("trajectory_figure")
        verify(Path("paper/generalist/trajectory-compute.pdf"))
    save(
        OUT / "clean-development-results.json",
        {
            "commit": commit,
            "score_environment": versions,
            "ordinary_parents": {str(p): digest(repo / p) for p in paths},
            "rebuilt": expected,
            "commands": [*setup_costs, *timings],
            "matplotlib": importlib.metadata.version("matplotlib"),
            "reconstructed_224_request_panels": panels,
            "scope": "Clean sparse checkout, individually pinned source bytes and local tokenizer, shared external scorer dependencies, committed raw native decisions and three parent weight files. Recomputed the listed complete 224-request panels from their raw generations, paired effects, rulebook worlds, combined weights, structural overlap with actual fit inputs, dictionary replies, complete-group transfer results and the plotted six-reader PDF. Stored native timings are replayed from the original hardware records.",
        },
    )
    print("Verified", len(expected), "reconstructed artifacts")
