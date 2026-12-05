"""Rebuild the generalist corpora in a clean checkout using verified source bytes only."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT, ROOT
from scripts.generalist_sources import verify


def rebuild_calculator(checkout, repo, commit, *, native_results=False):
    pin = read(ROOT / "calculator-learning.json")
    supplied = {
        **pin["sources"],
        "data/research_external/tatqa/tatqa_dataset_dev.json": read(
            ROOT / "exhibit-alignment-transfer.json"
        )["source"],
        **{k: v for k, v in pin["protected"].items() if ":" not in k},
        "data/generalist/training.jsonl": read(ROOT / "training.json")["sha256"],
        "data/generalist/distill.jsonl": read(ROOT / "distill-data.json")["sha256"],
    }
    for name, sha in supplied.items():
        original = repo / name
        new = checkout / name
        if digest(original) != sha:
            raise ValueError(f"Calculator dependency differs: {name}")
        if new.exists():
            if digest(new) != sha:
                raise ValueError(f"Committed source differs: {name}")
        else:
            new.parent.mkdir(parents=True, exist_ok=True)
            new.symlink_to(original)
    paths = {
        "data/generalist/calculator-learning.jsonl": pin["training"],
        "data/generalist/calculator-exhibit-worlds.json": pin["evaluation"],
        "data/generalist/calculator-exhibits.json": pin["requests"],
        str(OUT / "calculator-learning/training-exhibits.json"): pin["training_worlds"],
        str(OUT / "calculator-learning/qualification.json"): digest(
            OUT / "calculator-learning/qualification.json"
        ),
    }
    if any((checkout / p).exists() for p in paths):
        raise ValueError("Preexisting calculator outputs in the fresh checkout")
    env = dict(os.environ, PYTHONPATH=str(checkout), HF_HUB_OFFLINE="1")
    costs = {}
    for stage, args in (
        ("generalist_calculator_data", []),
        ("generalist_calculator_results", ["qualification"]),
        ("generalist_exhibit_retrieval", []),
        ("generalist_exhibit_boundaries", []),
    ):
        start = time.monotonic()
        subprocess.run(
            [sys.executable, "-m", "scripts." + stage, *args],
            cwd=checkout,
            env=env,
            check=True,
        )
        costs[stage] = time.monotonic() - start
    for p, sha in paths.items():
        if (checkout / p).is_symlink() or digest(checkout / p) != sha:
            raise ValueError(f"Regenerated artifact differs: {p}")
    for p in ("calculator-learning.json", "calculator-exhibits.json"):
        if digest(checkout / ROOT / p) != digest(ROOT / p):
            raise ValueError(f"Enrollment differs: {p}")
    index = Path("data/generalist/exhibit-examples.sqlite")
    if digest(checkout / index) != digest(
        repo / "research/data/generalist-exhibit-examples.sqlite"
    ):
        raise ValueError("Rebuilt exemplar index differs from the released bytes")
    paths[str(index)] = digest(checkout / index)
    compared_rows = {}
    for name in ("retrieved-programs", "retrieved-program-interventions"):
        path = OUT / "calculator-learning" / (name + ".json")
        original, rebuilt = read(repo / path), read(checkout / path)
        if name == "retrieved-programs":
            for value in (original, rebuilt):
                for key in (
                    "build_seconds",
                    "restore_seconds",
                    "query_seconds",
                    "median_query_seconds",
                    "p95_query_seconds",
                ):
                    value.pop(key)
                for row in value["predictions"]:
                    row.pop("seconds")
        else:
            # This digest includes original wall times. Validate each dependency in its own checkout.
            for value, root in ((original, repo), (rebuilt, checkout)):
                if value.pop("frozen_answers") != digest(
                    root / OUT / "calculator-learning/retrieved-programs.json"
                ):
                    raise ValueError(
                        "Counterfactuals refer to different retrieval answers"
                    )
        if original != rebuilt:
            raise ValueError(f"Recomputed decisions or interventions differ: {path}")
        compared_rows[name] = len(
            rebuilt["predictions"] if name == "retrieved-programs" else rebuilt["rows"]
        )
    # Give the second reader the index rebuilt in this checkout, after verifying its
    # bytes against the shipped index. None of the new evaluation receipts are inputs.
    deployed = checkout / "research/data/generalist-exhibit-examples.sqlite"
    deployed.parent.mkdir(parents=True, exist_ok=True)
    os.link(checkout / index, deployed)
    (checkout / "paper/generalist").mkdir(parents=True, exist_ok=True)
    additional = [
        ("exhibit_transfer", []),
        ("calculator_transfer", ["enroll"]),
        *(
            ("exhibit_alignment", [split])
            for split in ("training", "development", "transfer")
        ),
        ("exhibit_boundaries", ["--aligned"]),
        ("exhibit_transfer", ["--overlap"]),
        ("exhibit_figure", []),
    ]
    for module, args in additional:
        start = time.monotonic()
        subprocess.run(
            [sys.executable, "-m", "scripts.generalist_" + module, *args],
            cwd=checkout,
            env=env,
            check=True,
        )
        costs[" ".join([module, *args])] = time.monotonic() - start
    folder = OUT / "calculator-learning"
    for item in (
        folder / "heading-transfer-worlds.json",
        folder / "heading-transfer-overlap.json",
        ROOT / "calculator-tatqa.json",
        Path("data/generalist/calculator-tatqa.json"),
        Path("paper/generalist/exhibit-alignment.pdf"),
    ):
        before = digest(repo / item)
        if (checkout / item).is_symlink() or digest(checkout / item) != before:
            raise ValueError(f"Changed reconstructed artifact {item}")
        paths[str(item)] = before
    for split in ("training", "development", "transfer"):
        path = folder / ("heading-alignment-" + split + ".json")
        results = []
        for directory in (repo, checkout):
            value = read(directory / path)
            for k in (
                "setup_before_open_seconds",
                "total_command_work_seconds",
                "original_index_build_seconds",
            ):
                value.pop(k)
            for report in value["reports"].values():
                for k in ("median_seconds", "p95_seconds", "service_seconds"):
                    report.pop(k)
            for records in value["records"].values():
                for row in records.values():
                    row.pop("seconds")
            results.append(value)
        if results[0] != results[1]:
            raise ValueError(
                f"Changed coordinates, programs, decisions or intervals on {split}"
            )
        compared_rows[path.stem] = sum(len(v) for v in results[0]["records"].values())
    interventions = []
    for directory in (repo, checkout):
        value = read(directory / folder / "aligned-program-interventions.json")
        if value.pop("frozen_answers") != digest(
            directory / folder / "heading-alignment-development.json"
        ):
            raise ValueError("Changed source of program intervention")
        interventions.append(value)
    if interventions[0] != interventions[1]:
        raise ValueError("Component interventions changed")
    compared_rows["aligned-program-interventions"] = len(interventions[0]["rows"])
    if native_results:
        from scripts.generalist_rebuild_exhibit_results import rebuild
        rebuild(checkout, repo, commit, env, costs)
        return
    save(
        OUT / "calculator-learning/clean-inputs.json",
        {
            "commit": commit,
            "verified_supplied": supplied,
            "historical_git_inputs": pin["historical_panels"],
            "regenerated": paths,
            "verified_decision_rows_excluding_wall_times": compared_rows,
            "seconds": costs,
            "scope": "Fresh checkout. Supplied the pinned tokenizer, public source files and verified prior training and exclusion cohorts. Built both new training representations, all exhibit queries, reference bindings, teacher executions and split hashes without model outputs or fitted weights.",
        },
    )


def rebuild_delivery(checkout, repo, commit):
    from scripts.generalist_delivery_data import PIN, TRAIN
    from scripts.generalist_delivery_pairs import FOLDER, KEYS

    data = Path("data/generalist")
    delivered = read(PIN)
    supplied = {
        Path(k): v for k, v in delivered["sources"].items() if k.startswith("data/")
    }
    for name in ("training", "distill"):
        pin = ROOT / ("training.json" if name == "training" else "distill-data.json")
        supplied[data / (name + ".jsonl")] = read(pin)["sha256"]
    for split, spec in read(ROOT / "preference-data.json")["splits"].items():
        supplied[data / f"preferences-{split}.jsonl"] = spec["sha256"]
    for split, spec in read(ROOT / "panels.json")["splits"].items():
        supplied[data / (split + ".json")] = spec["sha256"]
    supplied[data / "field.json"] = read(ROOT / "field.json")["sha256"]
    for path, sha in supplied.items():
        if digest(repo / path) != sha:
            raise ValueError(path)
        destination = checkout / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(repo / path)
    expected = [
        TRAIN,
        KEYS,
        data / "delivery-pairs.json",
        data / "service-forks.json",
        FOLDER / "service-forks.json",
        FOLDER / "pair-shortcuts.json",
        FOLDER / "verified-training.json",
    ]
    if any((checkout / p).exists() for p in expected):
        raise ValueError("Clean checkout already contained generated decisions")
    env = dict(os.environ, PYTHONPATH=str(checkout), HF_HUB_OFFLINE="1")
    seconds = {}
    for stage, args in (
        ("delivery_data", []),
        ("delivery_verify", []),
        ("delivery_pairs", ["enroll"]),
        ("service_forks", ["enroll"]),
    ):
        start = time.monotonic()
        subprocess.run(
            [sys.executable, "-m", "scripts.generalist_" + stage, *args],
            cwd=checkout,
            env=env,
            check=True,
        )
        seconds[stage] = time.monotonic() - start
    expected.extend((PIN, ROOT / "delivery-pairs.json", ROOT / "service-forks.json"))
    checked = {}
    for path in expected:
        generated = checkout / path
        sha = digest(generated)
        if generated.is_symlink() or sha != digest(repo / path):
            raise ValueError(f"Clean reconstruction differed: {path}")
        checked[str(path)] = sha
    save(
        FOLDER / "clean-inputs.json",
        {
            "commit": commit,
            "supplied": {str(k): v for k, v in supplied.items()},
            "regenerated": checked,
            "seconds": seconds,
            "scope": "Fresh sparse checkout, local frozen tokenizer, previous training and exclusion corpora supplied. No trained weights, new fitting examples, service requests, or scorer results supplied.",
        },
    )


def run(
    extended=False,
    verified_revision=False,
    development_results=False,
    calculator_inputs=False,
    delivery_inputs=False,
    calculator_results=False,
):
    # The trajectory enrollment excludes earlier public preference sources.
    calculator_inputs = calculator_inputs or calculator_results
    extended = extended or verified_revision
    repo = Path.cwd().resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifests = read(ROOT / "upstream-inputs.json")
    if extended or verified_revision:
        dialogue = read(ROOT / "trajectory-dialogue-source.json")
        manifests[dialogue["local"]] = dialogue
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp) / "checkout"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--shared",
                "--no-checkout",
                str(repo),
                str(checkout),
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
            "loopqwen",
            "scripts",
            "research/diagnostics/generalist",
            "docs/measurements/middle-depth/standard-five",
            *(["docs/measurements/generalist/generation/calculator-exhibits", "docs/measurements/generalist/generation/calculator-tatqa"] if calculator_results else []),
            *(["experiments", "research/experiments"] if calculator_inputs or delivery_inputs else []),
            *(
                [
                    "research/sources/" + name
                    for name in (
                        "contrastive-worlds",
                        "multiworld-programs",
                        "grounded-service-turns",
                        "qualitative-pairs",
                        "human-assistance",
                    )
                ]
                if delivery_inputs
                else []
            ),
            *(
                [
                    "docs/measurements/generalist/generation/development",
                    "docs/measurements/generalist/procedure-transfer/rules",
                    "docs/measurements/procedure/rules-fit",
                    "research/diagnostics/procedure",
                ]
                if development_results
                else []
            ),
            *(
                [
                    "adapters/generalist",
                    "experiments",
                    "research/experiments",
                    "docs/measurements/generalist/generation/seed-proposals",
                ]
                if verified_revision
                else []
            ),
        )
        git("checkout", "--detach", commit)
        if delivery_inputs:
            rebuild_delivery(checkout, repo, commit)
            return
        if calculator_inputs:
            rebuild_calculator(checkout, repo, commit, native_results=calculator_results)
            return
        for name, spec in manifests.items():
            orig = repo / name
            verify(orig, spec)
            new = checkout / name
            if new.exists():
                verify(new, spec)
            else:
                new.parent.mkdir(parents=True, exist_ok=True)
                new.symlink_to(orig)
        wb = Path("data/generalist/wildbench/wb.parquet")
        if digest(repo / wb) != read(ROOT / "field.json")["source_sha"]:
            raise ValueError(wb)
        (checkout / wb).parent.mkdir(parents=True, exist_ok=True)
        (checkout / wb).symlink_to(repo / wb)
        env = dict(os.environ, PYTHONPATH=str(checkout), HF_HUB_OFFLINE="1")
        if verified_revision:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from scripts import generalist_mine, generalist_seed_proposals, generalist_verified_revision_data",
                ],
                cwd=checkout,
                env=env,
                check=True,
            )
        commands = [
            ("generalist_material",),
            ("generalist_panel",),
            ("generalist_field",),
            ("generalist_retention", "build"),
            ("generalist_distill_data",),
        ]
        if development_results:
            commands = commands[:2]
        if extended:
            commands.append(("generalist_pairs",))
        if extended or verified_revision:
            commands.append(("generalist_trajectory_data",))
        if verified_revision:
            commands.extend(
                [
                    ("generalist_mine", "enroll"),
                    ("generalist_seed_proposals", "enroll"),
                    ("generalist_seed_proposals", "collect"),
                    ("generalist_verified_revision_data",),
                ]
            )
        costs = []
        for stage, *args in commands:
            start = time.monotonic()
            proc = subprocess.run(
                [sys.executable, "-m", "scripts." + stage, *args],
                cwd=checkout,
                env={**env, "HF_HUB_OFFLINE": "0"}
                if stage == "generalist_pairs"
                else env,
                text=True,
                capture_output=True,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError(stage + "\n" + proc.stderr[-2000:])
            costs.append(
                {
                    "module": stage,
                    "arguments": args,
                    "seconds": time.monotonic() - start,
                }
            )
            print(stage, flush=True)
        if development_results:
            from scripts.generalist_rebuild_results import rebuild

            rebuild(checkout, repo, env, commit, costs)
            return
        expected = {
            "training.jsonl": read(ROOT / "training.json")["sha256"],
            "distill.jsonl": read(ROOT / "distill-data.json")["sha256"],
        }
        if extended or verified_revision:
            expected["trajectory.jsonl"] = read(ROOT / "trajectory-data.json")["sha256"]
        if extended:
            for split, spec in read(ROOT / "preference-data.json")["splits"].items():
                expected["preferences-" + split + ".jsonl"] = spec["sha256"]
        if verified_revision:
            for stem, filename in (
                ("training-errors", "training-errors.json"),
                ("seed-proposals", "seed-proposals.json"),
                ("verified-revision-data", "verified-revision.jsonl"),
            ):
                expected[filename] = read(ROOT / (stem + ".json"))["sha256"]
            expected["verified-seed-pairs.json"] = read(OUT / "seed-proposals.json")[
                "data_sha256"
            ]
            produced = checkout / OUT / "seed-proposals.json"
            if digest(produced) != digest(OUT / "seed-proposals.json"):
                raise ValueError("Training-only paired predictions or costs changed")
        expected.update(
            {
                s + ".json": m["sha256"]
                for s, m in read(ROOT / "panels.json")["splits"].items()
            }
        )
        for s in ("field", "retention"):
            expected[s + ".json"] = read(ROOT / (s + ".json"))["sha256"]
        for name, sha in expected.items():
            p = checkout / "data/generalist" / name
            if p.is_symlink() or digest(p) != sha:
                raise ValueError("Rebuilt corpus differs: " + name)
        dirty = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                "HEAD",
                "--",
                "research/diagnostics/generalist",
            ],
            cwd=checkout,
            text=True,
        ).strip()
        if dirty:
            raise ValueError("Regenerated registration differs: " + dirty)
        save(
            OUT
            / (
                "clean-verified-revision-inputs.json"
                if verified_revision
                else "clean-trajectory-inputs.json"
                if extended
                else "clean-inputs.json"
            ),
            {
                "commit": commit,
                "inputs": len(manifests) + 1,
                "remote_preference_shards": read(ROOT / "preference-data.json")[
                    "shards"
                ]
                if extended
                else {},
                "rebuilt": expected,
                "costs": costs,
                "scope": "Fresh checkout with pinned source inputs and tokenizer. Supplied committed native training predictions and their two parent deltas for identity checks. Reconstructed every enrolled training cohort and the deduplicated fitting stream; read pinned upstream preference shards for standing exclusions."
                if verified_revision
                else "New sparse checkout with individually verified source files, previously enrolled standard-five requests, original field Parquet and pinned local tokenizer. No generated generalist cohort, student release or optimizer state supplied.",
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Also rebuild preference pairs from the pinned upstream shards and the complete trajectories.",
    )
    parser.add_argument(
        "--verified-revision",
        action="store_true",
        help="Rebuild both proposal cohorts and verified fitting inputs from committed native generations.",
    )
    parser.add_argument(
        "--development-results",
        action="store_true",
        help="Rebuild service and transfer results from released native generations in a new checkout.",
    )
    parser.add_argument(
        "--calculator-inputs",
        action="store_true",
        help="Rebuild and execute the exhibit and school targets using verified upstream corpora.",
    )
    parser.add_argument(
        "--delivery-inputs",
        action="store_true",
        help="Rebuild the paired human training data, source forks and executable controls.",
    )
    parser.add_argument("--calculator-results", action="store_true", help="Rebuild the revised financial exhibits, score frozen native replies, and regenerate the program figure.")
    args = parser.parse_args()
    if args.calculator_results and any((args.extended, args.verified_revision, args.development_results, args.calculator_inputs, args.delivery_inputs)):
        parser.error("--calculator-results is a standalone clean reproduction")
    if args.delivery_inputs and any(
        (
            args.calculator_inputs,
            args.extended,
            args.verified_revision,
            args.development_results,
        )
    ):
        parser.error("--delivery-inputs is a separate clean reproduction")
    if args.calculator_inputs and (
        args.development_results or args.extended or args.verified_revision
    ):
        parser.error("--calculator-inputs rebuilds the calculator study separately")
    if args.development_results and (args.extended or args.verified_revision):
        parser.error("--development-results is a separate clean reproduction")
    run(**vars(args))
