"""Sum actual native work, complete and partial replies, and measured storage."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_calendar_handoff import (
    READERS as CALENDAR,
)
from scripts.generalist_calendar_handoff import (
    SPLIT as CALENDAR_SPLIT,
)
from scripts.generalist_operand_data import ARMS, FOLDER, OUT
from scripts.generalist_operand_demo import DEST as INSTALLED
from scripts.generalist_operand_demo import READERS as DEMOS
from scripts.generalist_operand_probe import PROBE
from scripts.generalist_operand_probe import READERS as PROBED
from scripts.generalist_operand_visit import READERS as VISITS
from scripts.generalist_operand_visit import SPLIT as VISIT_SPLIT


def raw(split, protocol, arm):
    root = OUT / "generation" / split / protocol / "batch-8" / arm
    records = [r for p in sorted(root.glob("*.json")) for r in read(p)["rows"]]
    if len({r["id"] for r in records}) != len(records):
        raise ValueError(root)
    return {
        "generated": len(records),
        "capped": sum(r["capped"] for r in records),
        "generation_tokens": sum(len(r["ids"]) for r in records),
    }


def worker_costs(folder):
    receipts = [read(p) for p in sorted((folder / "charges").glob("*.json"))]
    if not receipts or any(r["status"] == "running" for r in receipts):
        raise ValueError("Workers still active")
    stages = Counter()
    subgroups = Counter()
    disk = defaultdict(Counter)
    for r in receipts:
        stages[r["stage"]] += r["seconds"]
        if "additional_budget" in r:
            subgroups[r["additional_budget"]] += r["seconds"]
        if "final_process_disk_io" in r:
            disk[r["stage"]].update(
                {
                    k: n - r["initial_process_disk_io"][k]
                    for k, n in r["final_process_disk_io"].items()
                }
            )
    return {
        "stages_seconds": stages,
        "additional_within_eval_seconds": subgroups,
        "jobs": receipts,
        "process_disk_io_delta_bytes": disk,
        "peak_mlx_bytes": max(
            v["peak"]
            for r in receipts
            for v in (r.get("last", {}), r.get("final", {}))
            if "peak" in v
        ),
        "max_initial_to_final_swap_growth": max(
            [0]
            + [
                r["final"]["swap"] - r["initial"]["swap"]
                for r in receipts
                if "final" in r
            ]
        ),
    }


def account():
    ledger = worker_costs(FOLDER)
    resources = {
        k: ledger.pop(k) for k in ("peak_mlx_bytes", "max_initial_to_final_swap_growth")
    }
    core = {}
    for a in ARMS:
        core[a] = {
            k: raw(*k.split("/"), a)
            for k in (
                "development/thinking",
                "development/thinking-long",
                "calculator-exhibits/thinking",
                "calculator-tatqa/thinking",
                "report-context/thinking",
            )
        }
    calendar = {a: raw(CALENDAR_SPLIT, "thinking", a) for a in CALENDAR}
    visit = {a: raw(VISIT_SPLIT, "thinking-long", a) for a in VISITS}
    installed = {
        a: len(read(INSTALLED / (a + ".json"))["replies"])
        for a in DEMOS
        if (INSTALLED / (a + ".json")).exists()
    }
    probes = {
        a: sum(len(read(p)["rows"]) for p in (PROBE / a).glob("*.json")) for a in PROBED
    }
    retention = {a: len(read(OUT / "retention" / (a + ".json"))["rows"]) for a in ARMS}
    counted = (
        sum(r["generated"] for v in core.values() for r in v.values())
        + sum(r["generated"] for v in (calendar, visit) for r in v.values())
        + sum(installed.values())
    )
    result = read(FOLDER / "result.json")
    private = sum(result["arms"][a]["storage"]["apfs_private"] for a in ARMS)
    costs = {
        **ledger,
        "new_native_generations": counted,
        "core": core,
        "calendar": calendar,
        "visit": visit,
        "installed": installed,
        "forced_location_sources": probes,
        "retention_rows": retention,
        "incremental_fit_inventory_private_bytes": private,
        "training_updates": sum(
            result["arms"][a]["training"]["sums"]["updates"] for a in ARMS
        ),
        **resources,
        "core_report": digest(FOLDER / "result.json"),
        "scope": "New native generations exclude historical controls, calculator re-scoring, execution-only systems, likelihood inputs and forced-prefix probes. A cap still counts as one attempted native reply. Retained private fit files are the four deltas and their last two optimizer generations. Device peak is MLX allocation. System-wide swap growth is observed at worker boundaries.",
    }
    save(FOLDER / "costs.json", costs)
    print(ledger["stages_seconds"], counted, private, flush=True)


if __name__ == "__main__":
    account()
