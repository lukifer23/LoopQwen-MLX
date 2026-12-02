"""Rebuild the serving frontier from atomic measured history shards."""

import json
from collections import defaultdict
from statistics import median

import matplotlib.pyplot as plt

from loopqwen.io import digest, read, save
from scripts.native_cost import MODES, OUT, PANEL


def main():
    summary = {}
    for arm in ("base", "tuned"):
        groups = [
            read(OUT / arm / (json.loads(line)["id"] + ".json"))
            for line in PANEL.read_text().splitlines()
        ]
        stats = defaultdict(list)
        for g in groups:
            for mode, rec in g["modes"].items():
                requests = rec["requests"]
                assert len(requests) == 6
                for j in (2, 4):
                    for k in (0, 1):
                        assert (
                            requests[j + k]["prediction"] == requests[k]["prediction"]
                        )
                stat = {
                    "correct": sum(r["correct"] for r in requests[:2]),
                    "members": 2,
                    "bytes": rec["serialized_bytes"],
                    "delta_bytes": rec["delta_hybrid_bytes"],
                    "payload": rec["tensor_or_payload_bytes"],
                    "save_s": rec["save_s"],
                    "prefill_s": rec["prefill_s"],
                    "warm_first_token_s": median(
                        r["first_token_s"] for r in requests[2:]
                    ),
                    "warm_answer_s": median(r["answer_s"] for r in requests[2:]),
                    "cold_answer_s": median(r["answer_s"] for r in requests[:2]),
                    "far": requests[0]["correct"],
                    "near": requests[1]["correct"],
                }
                setup = rec["save_s"] + rec["prefill_s"]
                stat["one_request_s"] = setup + stat["warm_answer_s"]
                stat["two_requests_per_query_s"] = (
                    setup / 2 + sum(r["answer_s"] for r in requests[2:]) / 4
                )
                stats[g["length"], g["n"], mode].append(stat)
        rows = []
        for (length, n, mode), xs in stats.items():
            rows.append(
                dict(
                    length=length,
                    n=n,
                    mode=mode,
                    correct=sum(v["correct"] for v in xs),
                    members=4,
                    **{
                        k: median(x[k] for x in xs)
                        for k in (
                            "bytes",
                            "payload",
                            "delta_bytes",
                            "warm_first_token_s",
                            "warm_answer_s",
                            "cold_answer_s",
                            "one_request_s",
                            "two_requests_per_query_s",
                            "prefill_s",
                            "save_s",
                        )
                    },
                )
            )
        summary[arm] = rows
    save(OUT / "analysis.json", {"panel": digest(PANEL), "arms": summary})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    for ax, key, xlabel in zip(
        axes,
        ["bytes", "two_requests_per_query_s"],
        ["Serialized history (bytes + 1)", "Time per query, two queries (seconds)"],
    ):
        for mode in MODES:
            xs = [r for r in summary["tuned"] if r["mode"] == mode]
            ax.scatter(
                [median(r[key] for r in xs) + (1 if key == "bytes" else 0)],
                [100 * sum(r["correct"] for r in xs) / sum(r["members"] for r in xs)],
                label=mode,
                s=48,
                alpha=0.75,
            )
        ax.set(xscale="log", xlabel=xlabel, ylim=(-4, 104))
    axes[0].set_ylabel("Strict exact codes (%)")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig("paper/loopqwen-v3/fig-serving.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
