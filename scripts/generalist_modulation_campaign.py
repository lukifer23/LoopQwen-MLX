"""Train, restore and evaluate the four enrolled rank-basis models on the Mac."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_fit import RELEASE
from scripts.generalist_modulation_fit import ARMS, DEST, DIAGONAL, PIN, SEEDS, inputs
from scripts.generalist_operand_campaign import LONG, delivered
from scripts.generalist_operand_costs import worker_costs
from scripts.generalist_operand_results import flags, paired_sources
from scripts.generalist_release_cost import price_service
from scripts.generalist_service_precision import ARM as QBASE
from scripts.generalist_service_precision import DEST as PRECISION
from scripts.generalist_service_precision import contrast
from scripts.generalist_service_scale_campaign import arm_receipt, fitted, grade_arm
from scripts.generalist_service_scale_fit import FOLDER as SCALE
from scripts.generalist_service_scale_fit import PARENT


def results():
    done = [a for a in ARMS if (DEST / (a + ".json")).is_file()]
    compared = {}
    gate = {}
    for seed in SEEDS:
        fixed, conditional = [
            f"modulation-{m}-{seed}-6144-q8" for m in ("static", "conditional")
        ]
        if {fixed, conditional} <= set(done):
            a, b = (flags(k, LONG) for k in (conditional, fixed))
            compared[str(seed)] = {
                k: paired_sources([(a, b)], k)
                for k in ("content", "exact", "finished_content")
            }
            gate[str(seed)] = compared[str(seed)]["content"]["material"]
    quantized = (PRECISION / "result.json").is_file() and read(
        PRECISION / "result.json"
    )["complete"]
    result = {
        "registration": digest(PIN),
        "completed": done,
        "matched": compared,
        "matched_gates": gate,
        "replicated_mechanism": len(gate) == 2 and all(gate.values()),
        "portfolio": {
            a: {
                ctrl: contrast(a, ctrl)
                for ctrl in (("base", QBASE, PARENT) if quantized else ("base", PARENT))
            }
            for a in done
        },
    }
    ancestors = SCALE / "lifetime-cost.json"
    lifetime = read(ancestors)
    result["ancestor_costs"] = digest(ancestors)
    phases = dict(lifetime["phases"])
    if quantized:
        phases[QBASE] = read(PRECISION / "result.json")["native"][
            "development/thinking-long"
        ]
    for a in done:
        receipt = read(DEST / (a + ".json"))
        for ctrl, scored in result["portfolio"][a].items():
            upfront = receipt["worker_seconds"]
            if ctrl != PARENT:
                upfront += lifetime["parent_native_seconds"]
            scored["lifetime_cost"] = price_service(
                receipt["native"]["development/thinking-long"],
                phases[ctrl],
                upfront,
                scored["control_seconds"] - scored["seconds"],
                scored["success"] - scored["control"],
            )
        result["portfolio"][a]["broad_gates"] = receipt["gates"]
    if set(done) == set(ARMS):
        result["replicated_broad"] = {
            m: all(
                all(read(DEST / (f"modulation-{m}-{s}-6144-q8.json"))["gates"].values())
                for s in SEEDS
            )
            for m in ("conditional", "static")
        }
    save(DEST / "result.json", result)


def campaign():
    invoke, _ = commands(
        Path("outputs/generalist-rank-modulation"),
        DEST / "qualification-commands.json",
        wait_for_idle=True,
    )
    if (
        not (DEST / "qualification.json").is_file()
        or not read(DEST / "qualification.json")["passed"]
    ):
        invoke("modulation_qualify")
    states = {}
    for arm in ARMS:
        tag = arm.removesuffix("-q8")
        mode, seed = arm.split("-")[1:3]
        run, grade = commands(
            Path("outputs/generalist-rank-modulation") / arm,
            DEST / (arm + "-commands.json"),
            wait_for_idle=True,
        )
        try:
            if not (RELEASE / (tag + ".safetensors")).is_file():
                if not (
                    DEST / "fit" / (tag.removesuffix("-6144") + "-64.json")
                ).exists():
                    run("modulation_fit", mode, "--seed", seed, "--until", 64)
                run("modulation_fit", mode, "--seed", seed)
            run("recovery", tag)
            run("lineage_storage", tag)
            save(
                DEST / (arm + "-fit.json"),
                fitted(arm, folder=DEST, pin=PIN, training_rows=inputs(int(seed))),
            )
            grade_arm(arm, run, grade)
            arm_receipt(arm, folder=DEST, pin=PIN)
            states[arm] = {"completed": True, "receipt": digest(DEST / (arm + ".json"))}
            results()
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            states[arm] = {
                "completed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(arm, states[arm]["error"], flush=True)
        save(DEST / "disposition.json", {"registration": digest(PIN), "arms": states})
    if all(r["completed"] for r in states.values()):
        interventions = {}
        for arm in DIAGONAL:
            try:
                invoke("evaluate", arm, "development", "--protocol", "thinking-long")
                delivered(arm, invoke)
                a, b = (
                    flags(key, LONG) for key in (arm, arm.removesuffix("-diagonal"))
                )
                interventions[arm] = {
                    k: paired_sources([(a, b)], k)
                    for k in ("content", "finished_content", "exact")
                }
            except RuntimeError as exc:
                interventions[arm] = {"error": str(exc)}
            save(DEST / "diagonal.json", interventions)
    save(DEST / "costs.json", worker_costs(DEST))
    results()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("run", "results"))
    a = p.parse_args()
    campaign() if a.command == "run" else results()
