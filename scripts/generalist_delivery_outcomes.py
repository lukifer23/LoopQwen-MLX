"""Connect observed source-margin updates to earned paired decisions and ordinary delivery."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import paired
from scripts.generalist_delivery_data import DESIGN, PIN, TRAIN
from scripts.generalist_delivery_fit import positions
from scripts.generalist_delivery_pairs import ACTORS, FOLDER
from scripts.generalist_material import OUT, lines
from scripts.generalist_select import evidence


def exposure(mode):
    cohort = list(lines(TRAIN))
    enrolled = read(PIN)
    if digest(TRAIN) != enrolled["sha256"] or digest(DESIGN) != enrolled["design"]:
        raise ValueError("Changed training inputs")
    stats = defaultdict(Counter)
    probes = {}
    hashes = {}
    tag = f"delivery-{mode}-12031"
    for end in range(64, len(cohort) + 1, 64):
        path = FOLDER / "fit" / f"{tag}-{end}.json"
        p = read(path)
        hashes[str(path)] = digest(path)
        if (
            p["updates"] != end
            or p["identity"]["cohort"] != enrolled["sha256"]
            or p["identity"]["mode"] != mode
        ):
            raise ValueError(path)
        for step, (r, t) in enumerate(
            zip(p["records"], cohort[end - 64 : end], strict=True), end - 63
        ):
            if (
                r["step"],
                r["source"],
                r["family"],
                r["targets"],
                r["sequence"],
                r.get("member"),
            ) != (
                step,
                t["source"],
                t["family"],
                len(positions(t)),
                len(t["p"]) + len(t["a"]) - 1,
                t.get("member"),
            ):
                raise ValueError(f"Optimizer and enrolled target differ at {step}")
            family = r["family"]
            c = stats[family]
            for k in ("targets", "sequence", "seconds", "positive_ce"):
                c[k] += r[k]
            c["updates"] += 1
            c["clipped"] += r["gradient_norm"] > 1
            if "difference" in t:
                expected = 0.25 if mode == "contrast" else 0.0
                if (
                    r["coefficient"] != expected
                    or abs(r["loss"] - (r["positive_ce"] + expected * r["penalty"]))
                    > 1e-4
                ):
                    raise ValueError("Objective differs from enrollment")
                c["correct_before_update"] += r["margin"] > 0
                c["margin"] += r["margin"]
                c["penalty"] += r["penalty"]
            if "gradient_components" in r:
                if family in probes:
                    raise ValueError("Repeated gradient diagnostic")
                probes[family] = dict(
                    step=step, source=r["source"], **r["gradient_components"]
                )
    return dict(
        parent=p["identity"]["parent"],
        steps=len(cohort),
        optimizer_seconds=p["seconds"],
        gate=p["gate"],
        families=stats,
        gradients=probes,
        source_packs=hashes,
    )


def report():
    fits = {mode: exposure(mode) for mode in ("positive", "contrast")}
    if len({r["parent"] for r in fits.values()}) != 1:
        raise ValueError("Fit origins differ")
    inputs = {}

    def load(path):
        inputs[str(path)] = digest(path)
        return read(path)

    reports = {arm: load(FOLDER / "pairs" / (arm + ".json")) for arm in ACTORS}
    by_family = {}
    for family in ("full_rows", "qualitative", "service_reply", "all"):
        own = {}
        joint_finished = None
        groups = {}
        for arm, report in reports.items():
            rows = [
                r
                for r in report["rows"].values()
                if family == "all" or r["group"].startswith(family + "/")
            ]
            flags = {
                k: v
                for k, v in report["complete"].items()
                if family == "all" or k.startswith(family + "/")
            }
            finished = flags.keys() - {r["group"] for r in rows if r["capped"]}
            if arm in ACTORS[2:]:
                joint_finished = (
                    finished if joint_finished is None else joint_finished & finished
                )
            own[arm] = dict(
                requests=len(rows),
                groups=len(flags),
                correct=sum(r["correct"] for r in rows),
                complete=sum(flags.values()),
                capped=sum(r["capped"] for r in rows),
                donor_only=sum(
                    r["donor"] and not r["own"] and not r["capped"] for r in rows
                ),
                claims_both=sum(
                    r["donor"] and r["own"] and not r["capped"] for r in rows
                ),
            )
            groups[arm] = flags
        matched = paired(groups[ACTORS[3]], groups[ACTORS[2]])
        by_family[family] = dict(
            arms=own,
            matched=matched,
            both_completed=len(joint_finished),
            matched_on_finished=paired(
                *[{k: groups[a][k] for k in joint_finished} for a in ACTORS[2:][::-1]]
            )
            if joint_finished
            else None,
        )
    ordinary = {}
    for protocol in ("thinking", "thinking-long"):
        for arm in ACTORS[2:]:
            path = OUT / "comparison/development" / protocol / (arm + ".json")
            result = load(path)
            ordinary[f"{protocol}/{arm}"] = {
                k: result[k] for k in ("primary", "screen", "service")
            }
    effect = by_family["all"]["matched"]
    save(
        FOLDER / "outcomes.json",
        dict(
            design=digest(DESIGN),
            inputs=inputs,
            fits=fits,
            paired_generation=by_family,
            seconds={a: r["seconds"] for a, r in reports.items()},
            ordinary=ordinary,
            retention={a: evidence(a) for a in ACTORS[2:]},
            paired_objective_pass=effect["gain"] >= 0.05 and effect["interval"][0] > 0,
            scope="First seed. Short and long ordinary estimates are open development. Conditional results require both fitted arms to finish both editions and use a post-generation subset.",
        ),
    )


if __name__ == "__main__":
    report()
