"""Compare single shared releases by source, separating answer quality and service cost."""

import argparse

import numpy as np
from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT


def compare(
    candidate,
    split,
    protocol,
    control="base",
    control_protocol=None,
    source_disjoint=False,
):
    pair = [(candidate, protocol), (control, control_protocol or protocol)]
    a, b = [
        read(OUT / "scores" / split / policy / "batch-8" / (name + ".json"))
        for name, policy in pair
    ]
    ca, cb = [
        read(OUT / "content" / split / policy / (name + ".json"))
        for name, policy in pair
    ]
    side = []
    for report, audit in ((a, ca), (b, cb)):
        screen = {r["id"]: r["screen"] for r in audit["rows"]}
        side.append(
            {
                r["id"]: dict(
                    r, screen=screen.get(r["id"], r.get("strict_checker", False))
                )
                for r in report["rows"]
            }
        )
    arows, brows = side
    if arows.keys() != brows.keys():
        raise ValueError("paired requests differ")
    if source_disjoint:
        exposure = OUT / "source-exposure.json"
        subset = read(exposure)["splits"][split]
        keep = subset["retained_ids"]
        if set(keep) | {v["id"] for v in subset["excluded"]} != arows.keys():
            raise ValueError("Exposure audit differs from the scored requests")
        arows, brows = ({k: side[k] for k in keep} for side in (arows, brows))
    result = {}
    families = sorted({r["family"] for r in arows.values()})
    for measure in ("primary", "screen"):
        rng = np.random.default_rng(60279)
        boot = []
        panels = {}
        for name in families:
            keys = [k for k in sorted(arows) if arows[k]["family"] == name]
            if len({arows[k]["group"] for k in keys}) != len(keys):
                raise ValueError("one enrollment per independent group is required")
            x = np.array([arows[k][measure] for k in keys], int)
            y = np.array([brows[k][measure] for k in keys], int)
            diff = x - y
            draws = rng.choice(diff, (12000, len(keys))).mean(axis=1)
            boot.append(draws)
            panels[name] = dict(
                n=len(keys),
                candidate=int(x.sum()),
                base=int(y.sum()),
                gain=float(diff.mean()),
                rescued=int((diff > 0).sum()),
                spoiled=int((diff < 0).sum()),
                interval=np.quantile(draws, [0.025, 0.975]).tolist(),
            )
        macro = float(np.mean([x["gain"] for x in panels.values()]))
        interval = np.quantile(np.mean(boot, axis=0), [0.025, 0.975]).tolist()
        quality = (
            macro >= 0.10
            and interval[0] > 0.05
            and min(x["gain"] for x in panels.values()) >= -0.03
            and sum(x["gain"] > 0 for x in panels.values()) >= 4
        )
        result[measure] = dict(
            families=panels,
            macro_gain=macro,
            interval=interval,
            quality_threshold=quality,
        )
    ctime = a["seconds"]
    btime = b["seconds"]
    result["service"] = dict(
        candidate_seconds=ctime,
        base_seconds=btime,
        relative_time=ctime / btime,
        candidate_correct_per_minute=a["jobs_per_minute"],
        base_correct_per_minute=b["jobs_per_minute"],
        speed_threshold=ctime <= 0.8 * btime
        and a["jobs_per_minute"] >= 1.25 * b["jobs_per_minute"],
    )
    result["scope"] = (
        "One fitted seed at this operating point. The content screen requires independent review of supported answers. Broad success also requires the retention, transfer, long-budget and replication checks."
    )
    result["candidate"] = candidate
    result["control"] = control
    name = candidate if control == "base" else candidate + "-vs-" + control
    if control_protocol and control_protocol != protocol:
        result["control_protocol"] = control_protocol
        name += "-vs-" + control_protocol
    if source_disjoint:
        result["exposure_sha256"] = digest(exposure)
        result["registered_enrollment"] = subset["enrolled"]
        result["retained_enrollment"] = len(arows)
        result["service_scope"] = (
            "Service cost and correct jobs per minute refer to the original full workload. Quality differences and intervals in this sensitivity use retained sources only."
        )
        name += "-source-disjoint"
    save(OUT / "comparison" / split / protocol / (name + ".json"), result)
    print(
        candidate,
        split,
        [
            (k, result[k]["macro_gain"], result[k]["quality_threshold"])
            for k in ("primary", "screen")
        ],
        result["service"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("split")
    p.add_argument("--protocol", default="thinking")
    p.add_argument("--control", default="base")
    p.add_argument(
        "--control-protocol",
        choices=(
            "thinking",
            "thinking-long",
            "thinking-queued",
            "plain",
            "native-direct",
        ),
    )
    p.add_argument("--source-disjoint", action="store_true")
    args = vars(p.parse_args())
    compare(**args)
    if args["split"] in ("confirmation", "transfer") and not args["source_disjoint"]:
        compare(**{**args, "source_disjoint": True})
