"""Figures for the native-state study (lineage n1), generated from the measurement receipts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path("docs/measurements/loopqwen-n1")
OUT = Path("paper/loopqwen-v3")
INK, WARM, GREY, GREEN = "#204656", "#c0662b", "#8a9aa4", "#3f7d5a"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def depth_and_layers():
    m1 = json.load(open(R / "measure/m1/summary.json"))["summary"]
    m2b = json.load(open(R / "measure/m2b/summary.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    T = list(range(1, 9))
    ax[0].plot(T, [100 * m1["answer"][str(t)]["acc"] for t in T], "o-", color=WARM, label="answer only")
    ax[0].plot(T, [100 * m1["trace"][str(t)]["acc"] for t in T], "o-", color=INK, label="written trace")
    ax[0].axhline(12.5, color="#999", lw=0.7, ls=":")
    ax[0].set_xlabel("moves in the route"); ax[0].set_ylabel("accuracy (%)"); ax[0].legend(fontsize=7)
    ax[0].set_title("Base, few-shot, routing (120 per point)", fontsize=9)
    for j, c in zip((1, 2, 3, 4), ("#204656", "#3f6f86", "#6f9db0", "#a9c5d1")):
        ax[1].plot(range(25), [100 * v for v in m2b["answer_position_final"][str(j)]], color=c, label=f"{j} move{'s' if j > 1 else ''}")
    ax[1].plot(range(25), [100 * v for v in m2b["moves_end_current"]["1"]], "--", color=WARM, label="current station\n(boundary, 1 move)")
    ax[1].set_xlabel("layer (24 = after final norm)"); ax[1].set_ylabel("probe accuracy (%)")
    ax[1].set_title("Where the answer becomes decodable", fontsize=9); ax[1].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "fig-n1-depth.png", dpi=200)


def handoff():
    sizes = [3, 6, 12, 24]
    recs = {n: json.load(open(R / f"measure/m3b/N{n}.json"))["summary"]["cond"]["all"] for n in sizes}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    base = json.load(open(R / "train/baseline-noE/summary.json"))["results"]
    x = np.arange(len(sizes)); w = 0.2
    for i, (k, lab, col) in enumerate((("full", "full cache", INK), ("kv_only", "attention KV only", GREY), ("gdn_only", "GDN state only", WARM), ("none", "none", "#ccc"))):
        ax[0].bar(x + (i - 1.5) * w, [100 * recs[n][k]["member_own_correct"] for n in sizes], w, label=lab, color=col)
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{n} units" for n in sizes]); ax[0].set_ylabel("exact 4-digit recall (%)")
    ax[0].set_title("Base, handoff after the prefix (60 pairs)", fontsize=9); ax[0].set_ylim(0, 135); ax[0].legend(fontsize=6.5, loc="upper center", ncol=2)
    ev = json.load(open(R / "train/main/summary.json"))["evals"]
    steps = sorted(int(s) for s in ev)
    for n, col in zip((3, 6, 12, 24), ("#204656", "#3f7d5a", "#c0662b", "#8a9aa4")):
        ax[1].plot([0] + steps, [0] + [100 * ev[str(s)][str(n)]["gdn_only"]["own"] for s in steps], "o-", color=col, label=f"{n} units")
    ax[1].set_xlabel("fine-tuning updates (LoRA, 9.3M parameters)"); ax[1].set_ylabel("GDN-state-only recall (%)")
    ax[1].set_title("Training the native state to carry (40 pairs)", fontsize=9); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig-n1-carry.png", dpi=200)


if __name__ == "__main__":
    depth_and_layers(); handoff(); print("ok")
