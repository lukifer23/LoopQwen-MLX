"""Fit and compare both predeclared verified-answer objectives on identical material."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT, ROOT
from scripts.generalist_qualification import confirmations
from scripts.generalist_select import evidence


def campaign(phase):
    enrolled = read(ROOT / "verified-revision-data.json")
    if (
        enrolled["design"] != digest(ROOT / "verified-revision.md")
        or not read(OUT / "seed-proposals.json")["training_eligible"]
    ):
        raise ValueError("Verified study did not qualify")
    folder = OUT / "revision-campaign"
    run, grade = commands(
        Path("outputs/generalist-verified-revision") / phase,
        folder / (phase + "-commands.json"),
    )

    def arm_name(mode, seed):
        return f"revision-{mode}-{seed}-2048-q8"

    def fit(mode, seed):
        name = arm_name(mode, seed).removesuffix("-q8")
        target = RELEASE / (name + ".safetensors")
        if not target.exists():
            run("trajectory_fit", mode, "--seed", seed, "--until", 2048)
        release = read(target.with_suffix(".json"))
        if (
            digest(target) != release["sha256"]
            or release["identity"]["data"] != enrolled["sha256"]
        ):
            raise ValueError("Derived training release differs")
        path = OUT / "verified-resume" / (name + ".json")
        if not path.exists() or read(path)["release"] != release["sha256"]:
            run("recovery", name)

    def evaluate(arm, seed):
        completion = folder / (arm + "-development.json")
        weights = digest(RELEASE / (arm.removesuffix("-q8") + ".safetensors"))
        if completion.exists():
            old = read(completion)
            if old["weights"] != weights or any(
                digest(Path(k)) != expected
                for k, expected in old["measurements"].items()
            ):
                raise ValueError("Completed development evidence has changed")
            return
        parent = f"preference-{seed}-2048-q8"
        for policy in ("thinking", "thinking-long"):
            grade(arm, policy)
            for control in ("base", parent):
                run(
                    "compare",
                    arm,
                    "development",
                    "--control",
                    control,
                    "--protocol",
                    policy,
                )
        run("retention", arm)
        run("retention_effects", arm, "base")
        run("coqa", arm)
        paths = [
            OUT / "retention" / (arm + ".json"),
            OUT / "retention-effects" / (arm + "-vs-base.json"),
            OUT / "coqa/development/thinking" / (arm + ".json"),
        ]
        for protocol in ("thinking", "thinking-long"):
            paths.extend(
                [
                    OUT / "scores/development" / protocol / "batch-8" / (arm + ".json"),
                    OUT / "content/development" / protocol / (arm + ".json"),
                    OUT / "comparison/development" / protocol / (arm + ".json"),
                    OUT
                    / "comparison/development"
                    / protocol
                    / (arm + "-vs-" + parent + ".json"),
                ]
            )
            batches = sorted(
                (OUT / "generation/development" / protocol / "batch-8" / arm).glob(
                    "*.json"
                )
            )
            if len(batches) != 28 or sum(len(read(p)["rows"]) for p in batches) != 224:
                raise ValueError("Incomplete raw development streams")
            paths.extend(batches)
        save(
            completion,
            {"weights": weights, "measurements": {str(p): digest(p) for p in paths}},
        )

    def practical_readers():
        # Both controls were already enrolled in the original campaign.
        # All later candidates reuse these complete native outputs.
        if (
            read(OUT / "controls/instruct-template.json")[
                "identical_templates_for_requests"
            ]
            != 224
        ):
            raise ValueError(
                "Instruction reader requires a separate native-template panel"
            )
        for control in ("base-q8", "instruct-q4"):
            grade(control)
            for candidate in (
                "preference-12031-2048-q8",
                "average-seed-3072-q8",
                arm_name("contrast", 12031),
                arm_name("preserve", 12031),
            ):
                if (
                    OUT / "scores/development/thinking/batch-8" / (candidate + ".json")
                ).is_file():
                    run("compare", candidate, "development", "--control", control)

    def direct_readers():
        actors = ("base", "instruct-q4", "preference-12031-2048-q8")
        output = folder / "native-direct.json"
        if output.exists():
            old = read(output)
            if old["design"] != digest(ROOT / "native-direct.md") or any(
                digest(Path(path)) != sha for path, sha in old["measurements"].items()
            ):
                raise ValueError("Published direct-answer evidence changed")
            return
        results = {}
        paths = []
        for actor in actors:
            grade(actor, "native-direct")
            run(
                "compare",
                actor,
                "development",
                "--protocol",
                "native-direct",
                "--control",
                actor,
                "--control-protocol",
                "thinking",
            )
            prefix = actor if actor == "base" else actor + "-vs-" + actor
            path = (
                OUT
                / "comparison/development/native-direct"
                / (prefix + "-vs-thinking.json")
            )
            measured = read(path)
            results[actor] = {
                "quality_gain": measured["primary"]["macro_gain"],
                "quality_interval": measured["primary"]["interval"],
                "content_gain": measured["screen"]["macro_gain"],
                "relative_time": measured["service"]["relative_time"],
                "strict_improvement": measured["primary"]["interval"][0] > 0
                and measured["service"]["relative_time"] <= 0.8,
            }
            paths.append(path)
            paths.extend(
                sorted(
                    (OUT / "generation/development/native-direct/batch-8" / actor).glob(
                        "*.json"
                    )
                )
            )
        for actor, control in [
            (actors[1], actors[0]),
            (actors[2], actors[0]),
            (actors[2], actors[1]),
        ]:
            run(
                "compare",
                actor,
                "development",
                "--protocol",
                "native-direct",
                "--control",
                control,
            )
            prefix = actor if control == "base" else actor + "-vs-" + control
            paths.append(
                OUT / "comparison/development/native-direct" / (prefix + ".json")
            )
        save(
            output,
            {
                "design": digest(ROOT / "native-direct.md"),
                "within_reader": results,
                "measurements": {str(p): digest(p) for p in paths},
            },
        )

    if phase == "direct":
        direct_readers()
        return
    if phase == "practical":
        practical_readers()
        return
    if phase in ("serve-contrast", "serve-preserve"):
        mode = phase.removeprefix("serve-")
        name = arm_name(mode, 12031)
        if not (RELEASE / (name.removesuffix("-q8") + ".safetensors")).exists():
            raise ValueError("A full fitted release is required for development")
        evaluate(name, 12031)
        run("release_cost", "--revision", mode)
        run("allowance", name, "--against", "preference-12031-2048-q8")
        for installed in [name, "base"] if mode == "contrast" else [name]:
            try:
                run("stream_service", installed)
            except RuntimeError as exc:
                save(
                    folder / (installed + "-installed-incomplete.json"),
                    {
                        "error": str(exc),
                        "retry": f"python -m scripts.generalist_stream_service {installed}",
                    },
                )
        if phase == "serve-contrast":
            try:
                practical_readers()
            except RuntimeError as exc:
                save(
                    folder / "practical-incomplete.json",
                    {
                        "error": str(exc),
                        "retry": "python -m scripts.generalist_revision_campaign practical",
                    },
                )
            try:
                run("procedure_evaluation", "campaign")
            except RuntimeError as exc:
                save(
                    folder / "procedure-transfer-incomplete.json",
                    {
                        "error": str(exc),
                        "retry": "python -m scripts.generalist_procedure_evaluation campaign",
                    },
                )
        return
    if phase == "fit":
        for mode in ("contrast", "preserve"):
            fit(mode, 12031)
        return
    arms = [arm_name(mode, 12031) for mode in ("contrast", "preserve")]
    if phase == "evaluate":
        run("revision_audit", "paired", "--until", 2048)
        for name in arms:
            evaluate(name, 12031)
        for policy in ("thinking", "thinking-long"):
            run(
                "compare",
                arms[0],
                "development",
                "--control",
                arms[1],
                "--protocol",
                policy,
            )
        short = read(
            OUT
            / "comparison/development/thinking"
            / (arms[0] + "-vs-" + arms[1] + ".json")
        )["primary"]
        use = (
            short["macro_gain"] >= 0.05
            and short["interval"][0] > 0
            and min(x["gain"] for x in short["families"].values()) >= -0.03
        )
        selected = arms[0] if use else arms[1]
        record = evidence(selected)
        repl = selected.replace("-12031-", "-28019-")
        screens = confirmations([selected, repl])["arms"][selected]
        long = read(OUT / "comparison/development/thinking-long" / (selected + ".json"))
        save(
            folder / "selection.json",
            {
                "selected": record,
                "extra_contrastive_term_pass": use,
                "arms": [evidence(a) for a in arms],
                "eligible_for_replication": record["development_pass"]
                and long["primary"]["quality_threshold"]
                and all(x["qualified"] for x in screens.values()),
                "content": screens,
            },
        )
        try:
            direct_readers()
        except RuntimeError as exc:
            save(
                folder / "direct-incomplete.json",
                {
                    "error": str(exc),
                    "retry": "python -m scripts.generalist_revision_campaign direct",
                },
            )
        if not (OUT / "procedure-transfer/exact-result.json").exists():
            try:
                run("procedure_evaluation", "campaign-exact")
            except RuntimeError as exc:
                save(
                    folder / "exact-transfer-incomplete.json",
                    {
                        "error": str(exc),
                        "retry": "python -m scripts.generalist_procedure_evaluation campaign-exact",
                    },
                )
        return
    decision = read(folder / "selection.json")
    if not decision["eligible_for_replication"]:
        print(
            "Neither an unqualified selection nor its shared sources can open independent evaluation."
        )
        return
    first = decision["selected"]["arm"]
    mode = first.split("-")[1]
    fit(mode, 28019)
    second = arm_name(mode, 28019)
    evaluate(second, 28019)
    record = evidence(second)
    long = read(OUT / "comparison/development/thinking-long" / (second + ".json"))
    passes = (
        record["development_pass"]
        and long["primary"]["quality_threshold"]
        and confirmations([first, second])["passed"]
    )
    save(
        folder / "replication.json",
        {"arm": record, "eligible_for_independent_endpoints": passes},
    )
    if passes:
        for split in ("confirmation", "transfer"):
            for arm in ("base", first, second):
                grade(arm, split=split)
            for arm in (first, second):
                run("compare", arm, split)
        for arm in ("base", first, second):
            run("evaluate", arm, "field")
        for arm in (first, second):
            run("judge", "field", "--candidate", arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "phase",
        choices=(
            "fit",
            "serve-contrast",
            "serve-preserve",
            "practical",
            "direct",
            "evaluate",
            "replicate",
        ),
    )
    campaign(cli.parse_args().phase)
