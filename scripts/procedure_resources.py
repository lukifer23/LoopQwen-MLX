"""Aggregate observed machine costs, with distinct accounting for targets, process and payload."""

from collections import defaultdict
from importlib.metadata import version
import platform
import subprocess
import statistics
from loopqwen.io import read, save
from scripts.procedure_layout import OUT


def sysctl(key):
    return subprocess.check_output(["sysctl", "-n", key], text=True).strip()


def report():
    charges = [read(p) for p in (OUT / "charges").glob("*.json")]
    charges.sort(key=lambda x: x["dispatch"])
    samples = [r[k] for r in charges for k in ("initial", "last", "final") if k in r]
    settled = [x for x in charges if x["status"] != "running"]
    by = defaultdict(dict)
    for folder in (
        "fit",
        "conversion",
        "rules-fit",
        "rules-fit-71093",
        "rules-fit-time",
        "rules-fit-answers",
    ):
        for path in (OUT / folder).glob("*.json"):
            data = read(path)
            arm = path.stem.rsplit("-", 1)[0]
            for r in data["records"]:
                key = (folder, arm)
                if r["step"] in by[key]:
                    raise ValueError((key, r["step"]))
                by[key][r["step"]] = r
    training = {}
    for (folder, arm), steps in by.items():
        rs = list(steps.values())
        targets = sum(r.get("target_tokens", r.get("targets", 0)) for r in rs)
        seconds = sum(r["seconds"] for r in rs)
        training[f"{folder}/{arm}"] = dict(
            updates=len(rs),
            unique_ids=len({r["id"] for r in rs}),
            targets=targets,
            seconds=seconds,
            targets_per_second=targets / seconds if seconds else None,
            median_step=statistics.median(r["seconds"] for r in rs),
        )
    result = dict(
        chip=sysctl("machdep.cpu.brand_string"),
        ram_bytes=int(sysctl("hw.memsize")),
        os=platform.mac_ver()[0],
        python=platform.python_version(),
        packages={p: version(p) for p in ("mlx", "mlx-lm", "numpy", "transformers")},
        settled_worker_seconds=sum(c["seconds"] for c in settled),
        jobs=len(settled),
        running=[x["job"] for x in charges if x["status"] == "running"],
        max_observed_mlx_bytes=max(x["peak"] for x in samples),
        minimum_available_bytes=min(x["available"] for x in samples),
        free_volume_range=[
            min(x["free"] for x in samples),
            max(x["free"] for x in samples),
        ],
        swap_range=[min(x["swap"] for x in samples), max(x["swap"] for x in samples)],
        max_per_job_observed_swap_growth=max(
            max(
                x.get(k, x["initial"])["swap"] - x["initial"]["swap"]
                for k in ("initial", "last", "final")
            )
            for x in settled
        ),
        pressure_codes=sorted(set(x["pressure"] for x in samples)),
        training=training,
        status_counts={
            s: sum(r["status"] == s for r in charges)
            for s in {r["status"] for r in charges}
        },
        note="Resource values are observed process-boundary and periodic samples. Volume-wide free space and swap include other activity. Fit seconds exclude validation and process start. Time-twin continuation charges include only recorded additional updates in that record series.",
    )
    save(OUT / "resources.json", result)


if __name__ == "__main__":
    report()
