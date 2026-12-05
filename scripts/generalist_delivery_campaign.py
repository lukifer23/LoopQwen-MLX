"""Train both source-conditioned objectives, verify portable releases and compare their behavior."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_delivery_data import DESIGN, PIN
from scripts.generalist_delivery_pairs import ACTORS, FOLDER
from scripts.generalist_fit import RELEASE


def campaign():
    if read(PIN)["design"] != digest(DESIGN):
        raise ValueError("Training data were enrolled under a different design")
    run, grade = commands(Path("outputs/generalist-delivery"), FOLDER / "commands.json")
    run("delivery_verify")
    failures = {}

    def attempt(k, fn):
        try:
            fn()
        except RuntimeError as exc:
            failures[k] = str(exc)

    def fit(mode):
        name = f"delivery-{mode}-12031-2048"
        run("delivery_fit", mode)
        run("recovery", name)
        run("lineage_storage", name)

    for mode in ("positive", "contrast"):
        attempt(mode, lambda m=mode: fit(m))
    for arm in ACTORS:
        if (
            arm != "base"
            and not (RELEASE / (arm.removesuffix("-q8") + ".safetensors")).is_file()
        ):
            failures[arm] = "No complete portable release"
            continue

        def ordinary(name):
            for protocol in ("thinking", "thinking-long"):
                grade(name, protocol)
                for control in ACTORS[:2]:
                    run(
                        "compare",
                        name,
                        "development",
                        "--protocol",
                        protocol,
                        "--control",
                        control,
                    )
            run("retention", name)
            run("retention_effects", name, "base")

        if arm in ACTORS[2:]:
            attempt(arm + "/ordinary", lambda a=arm: ordinary(a))
        for module, split in (
            ("delivery_pairs", "delivery-pairs"),
            ("service_forks", "service-forks"),
        ):

            def matched(a=arm, s=split, m=module):
                run("evaluate", a, s)
                run(m, "score", "--arm", a)

            attempt(arm + "/" + split, matched)
    if all((FOLDER / "service-forks" / (arm + ".json")).exists() for arm in ACTORS):
        attempt("service comparison", lambda: run("service_forks", "compare"))
    if all((FOLDER / "pairs" / (arm + ".json")).exists() for arm in ACTORS):
        attempt("pair comparison", lambda: run("delivery_pairs", "compare"))
    for protocol in ("thinking", "thinking-long"):
        attempt(
            protocol,
            lambda p=protocol: run(
                "compare",
                ACTORS[-1],
                "development",
                "--protocol",
                p,
                "--control",
                ACTORS[-2],
            ),
        )
    save(
        FOLDER / "disposition.json",
        {"failures": failures, "registration": digest(DESIGN)},
    )
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    campaign()
