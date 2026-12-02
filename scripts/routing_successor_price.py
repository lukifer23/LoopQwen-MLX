"""Price the already registered routing pilot from two disposable optimizer runs."""

from statistics import median
from loopqwen.io import read, save, digest
from scripts.routing_successor_data import ROOT, OUT


def main():
    costs = {a: read(OUT / f"price-{a}.json")["times"] for a in ("k1", "k2")}
    # Charge the slowest measured step in each arm and twice Base development time per comparable request.
    per_update = sum(max(values) for values in costs.values())
    spent = sum(read(p)["seconds"] for p in (OUT / "charges").glob("*.json"))
    dev = [read(p) for p in (OUT / "development/base").glob("*.json")]
    per_request = max(
        sum(x["results"][m]["seconds"] for x in dev) / len(dev)
        for m in ["answer", "trace"]
    )
    cap = 3600
    budget_for_fit = cap * 0.8 - spent - 2 * per_request * 120 * 7 - 180
    steps = min(300, int(budget_for_fit / per_update) // 25 * 25)
    if steps < 25:
        raise ValueError("pilot exceeds its independent budget")
    config = dict(
        updates=steps,
        stage=read(OUT / "band.json")["depth"],
        per_arm_price=costs,
        measured_max_pair_update_seconds=per_update,
        prior_charged_s=spent,
        reserve_eval_and_overhead_s=2 * per_request * 120 * 7 + 180,
        overall_budget_s=cap,
        initial_seed=41051,
        shuffle_seed=41053,
        lr=1e-5,
        rank=16,
        scale=2,
        clip=1,
        training="One complete document per update, zero exemplars at fit, odd answer-only targets and even worked trace plus FINAL targets. Shared order and all supervised tokens. Evaluate with the same three mode-specific exemplars in every arm.",
        k2="Apply h+(G(h)-h)/2 on each of two shared-block visits; K1 full original block. No bridge parameters.",
        group_manifest=digest(ROOT / "manifests.sha256"),
    )
    save(ROOT / "pilot.json", config)
    print(
        "paired updates per arm",
        steps,
        "predicted fit seconds",
        round(steps * per_update),
        flush=True,
    )


if __name__ == "__main__":
    main()
