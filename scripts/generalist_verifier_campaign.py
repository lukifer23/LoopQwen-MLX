"""Run the two readout fits only after both sampled cohorts satisfy the registered gate."""

from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_operand_costs import worker_costs
from scripts.generalist_service_retry import ARMS
from scripts.generalist_service_retry import DEST as RETRY
from scripts.generalist_verifier_features import READERS
from scripts.generalist_verifier_pairs import DEST, PIN, opportunity


def campaign():
    finished = read(RETRY / "disposition.json")["arms"]
    if set(finished) != set(ARMS):
        raise ValueError("Wait for all enrolled second attempts")
    gate = opportunity()
    result = {
        "enrollment": digest(PIN),
        "opportunity": digest(DEST / "opportunity.json"),
        "arms": {},
    }
    if not gate["eligible"]:
        result["decision"] = (
            "Replicated check fitting closed at the available-alternative gate."
        )
        save(DEST / "disposition.json", result)
        print(result["decision"], flush=True)
        return
    run, _ = commands(
        Path("outputs/generalist-service-verifier"),
        DEST / "commands.json",
        wait_for_idle=True,
    )
    for arm in READERS:
        try:
            if not (DEST / "features" / arm / "corpus.json").exists():
                run("verifier_features", arm, "corpus")
            if not (DEST / "fits" / (arm + ".json")).exists():
                run("verifier_fit", arm, "--until", 1)
                run("verifier_fit", arm, "--until", 16)
            run("verifier_service", "recover", arm)
            if not (DEST / "features" / arm / "service.json").exists():
                run("verifier_features", arm, "service")
            run("verifier_service", "infer", arm)
            run("verifier_service", "grade", arm)
            result["arms"][arm] = {"result": digest(DEST / (arm + ".json"))}
        except RuntimeError as exc:
            result["arms"][arm] = {"error": str(exc)}
        save(DEST / "disposition.json", result)
    ledger = worker_costs(DEST)
    save(DEST / "costs.json", ledger)
    gates = {}
    for arm in READERS:
        p = DEST / (arm + ".json")
        if not p.exists():
            continue
        comps = read(p)["policies"]["residual"]["comparisons"]
        gates[arm] = {
            "material_over_greedy": comps["first"]["content"]["material"],
            "improved_over_frozen_checker": comps["self_check"]["content"]["gain"] > 0,
        }
    result["gates"] = gates
    result["replicated_service_gain"] = len(gates) == len(READERS) and all(
        all(g.values()) for g in gates.values()
    )
    result["costs"] = digest(DEST / "costs.json")
    save(DEST / "disposition.json", result)
    print(gates, result["replicated_service_gain"], flush=True)


if __name__ == "__main__":
    campaign()
