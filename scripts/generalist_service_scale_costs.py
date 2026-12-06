"""Price the scaled native releases, training exposure, partial evaluations and recovery."""

import platform
from importlib.metadata import version

from loopqwen.io import digest, read, save
from scripts.generalist_clearance_return import READERS, SPLIT
from scripts.generalist_operand_costs import raw, worker_costs
from scripts.generalist_service_scale_fit import ARMS, FOLDER, OUT, PIN
from scripts.procedure_resources import sysctl


def report():
    ledger = worker_costs(FOLDER)
    cores = {}
    fit = {}
    stats = {}
    for a in ARMS:
        p = FOLDER / (a + "-fit.json")
        if p.exists():
            fit[a] = read(p)
        retained = OUT / "retention" / (a + ".json")
        stats[a] = len(read(retained)["rows"]) if retained.exists() else 0
        cores[a] = {
            split: raw(split, protocol, a)
            for split, protocol in (
                ("development", "thinking-long"),
                ("calculator-exhibits", "thinking"),
                ("calculator-tatqa", "thinking"),
            )
        }
    dates = {a: raw(SPLIT, "thinking", a) for a in READERS}
    rss = [read(p) for p in sorted((FOLDER / "memory").glob("*.json"))]
    hardware = {
        "macos": platform.mac_ver()[0],
        "arch": platform.machine(),
        "python": platform.python_version(),
        "model": sysctl("hw.model"),
        "chip": sysctl("machdep.cpu.brand_string"),
        "ram": int(sysctl("hw.memsize")),
        "packages": {
            k: version(k) for k in ("mlx", "mlx-metal", "mlx-lm", "transformers")
        },
    }
    record = {
        **ledger,
        "enrollment": digest(PIN),
        "machine": hardware,
        "fit": fit,
        "resumable_generations": {
            a: read(OUT / "verified-resume" / (a.removesuffix("-q8") + ".json"))[
                "generations"
            ]
            for a in fit
        },
        "core": cores,
        "calendar_intervention": dates,
        "likelihood_rows": stats,
        "free_generations": sum(
            v["generated"] for c in cores.values() for v in c.values()
        )
        + sum(v["generated"] for v in dates.values()),
        "completed_fit_updates": sum(r["sums"]["updates"] for r in fit.values()),
        "private_fit_bytes": sum(v["storage"]["apfs_private"] for v in fit.values()),
        "rss_sampling": rss,
        "peak_observed_worker_rss": max(
            (r["peak_observed_rss"] for r in rss), default=None
        ),
        "scope": "Synchronized learner time, separately charged worker time, and scored free replies. The shared Base, starting release and historical comparator inference were already available. Five-second external RSS samples are lower bounds. First and last observation times identify uncovered intervals. System memory and free volume also reflect other processes.",
    }
    save(FOLDER / "costs.json", record)
    print(
        record["stages_seconds"],
        record["free_generations"],
        record["completed_fit_updates"],
    )


if __name__ == "__main__":
    report()
