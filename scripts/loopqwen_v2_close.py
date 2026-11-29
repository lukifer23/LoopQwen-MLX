"""Issue the registered two-miss stop receipt after transport and runtime verification."""

from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.loopqwen_v2_common import REPORT, SPEC
from scripts.loopqwen_v2_panel import ROOT
from scripts.loopqwen_v2_verify import MODULES


def close():
    screens = {}
    for split, branch in (("dev", "screen"), ("correction", "correction")):
        product = REPORT / split / "base-k2/decision.json"
        recurrence = REPORT / split / "k1-k2/decision.json"
        decision = read(product)
        if decision["passed"]:
            raise ValueError("A passing product screen requires downstream evaluation")
        pair = REPORT / "cli" / (branch + "-pair.json")
        restored = REPORT / "exports" / (branch + "-restore-check.json")
        if not read(pair)["passed"] or not read(restored)["matches"]:
            raise ValueError("Standalone verification incomplete")
        screens[branch] = {
            "product": digest(product),
            "thresholds": decision["gates"],
            "recurrence": digest(recurrence),
            "recurrence_thresholds": read(recurrence)["gates"],
            "offline_replay": digest(pair),
            "restored_archive": digest(restored),
            "fit": digest(REPORT / (branch + "-fit.json")),
            "cases": digest(product.parent / "scores.json"),
        }
    tests = {m: read(REPORT / "tests" / (m + ".json")) for m in MODULES}
    for name, result in tests.items():
        if result["exit"] or result["source"] != digest(Path("tests") / (name + ".py")):
            raise ValueError("Affected module verification incomplete: " + name)
    ledger = read(REPORT / "worker-manifest.json")
    if ledger["seconds"]["confirm"] != 0:
        raise ValueError("Unexpected confirmation dispatch")
    save(
        REPORT / "study-decision.json",
        {
            "status": "closed_after_two_development_misses",
            "rule": digest(SPEC),
            "qualification": read(REPORT / "architecture.json")["passed"],
            "restart": read(REPORT / "restart.json")["passed"],
            "screens": screens,
            "downstream": "Not opened. No expanded length, primary confirmation, 1024-token robustness, five-task parity, secondary cross-checks or replication estimate.",
            "broad_parity": "unresolved",
            "verified_relative_lift": "unresolved",
            "sealed": digest(ROOT / "sealed-manifest.json"),
            "worker_manifest": digest(REPORT / "worker-manifest.json"),
            "charged_seconds": ledger["total"],
            "verified_test_modules": len(tests),
        },
    )


if __name__ == "__main__":
    close()
