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
                    near_correct=sum(v["near"] for v in xs),
                    far_correct=sum(v["far"] for v in xs),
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
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharey=True)
    names = (
        "Full hybrid",
        "GDN only",
        "KV only",
        "Equal-byte KV",
        "4-bit KV + GDN",
        "Suffix only",
        "Exact replay",
        "Keyed lookup",
    )
    for i, n in enumerate((3, 12)):
        for ax, key, xlabel in zip(
            axes[i],
            ("length", "bytes", "two_requests_per_query_s"),
            (
                "Prefix tokens",
                "Serialized history (bytes + 1)",
                "Seconds per query, two queries",
            ),
        ):
            for j, (mode, name) in enumerate(zip(MODES, names)):
                xs = sorted(
                    (r for r in summary["tuned"] if r["mode"] == mode and r["n"] == n),
                    key=lambda r: r["length"],
                )
                ax.plot(
                    [r[key] + (key == "bytes") for r in xs],
                    [100 * r["correct"] / r["members"] for r in xs],
                    marker=("o", "s", "^", "x", "D", "+", "v", "*")[j],
                    alpha=0.8,
                    linewidth=0.8,
                    label=name,
                )
            ax.set(xscale="log", xlabel=xlabel, ylim=(-5, 106))
            if key == "length":
                ax.set_xticks([512, 1024, 2048, 4096], ["512", "1k", "2k", "4k"])
        axes[i, 0].set_ylabel(f"{n} live facts\nStrict exact codes (%)")
    axes[0, 2].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig("paper/loopqwen-v3/fig-serving.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
