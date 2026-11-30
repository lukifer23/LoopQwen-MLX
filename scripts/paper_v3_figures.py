"""Figures for the v3 draft, generated from the measurement receipts (no hand-entered numbers)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("docs/measurements/loopqwen-v3")
OUT = Path("paper/loopqwen-v3")
INK, WARM, GREY = "#204656", "#c0662b", "#8a9aa4"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def probe():
    s = json.load(open(R / "diag/probe/d1/summary.json"))["summary"]
    cells = [("final/blind", "final, blind"), ("mid/blind", "mid, blind"), ("final/aligned", "final, aligned*"),
             ("mid/aligned", "mid, aligned*"), ("literal/literal-blind", "token ids, blind"),
             ("final/blind/shuffle", "shuffled labels"), ("majority", "majority")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for a, fam, title in ((ax[0], "routing", "Routing: start node"), (ax[1], "ledger", "Ledger: 3 stocks + 3 prices")):
        vals = [100 * s[fam][k]["mean_field"] for k, _ in cells]
        cols = [INK, INK, GREY, GREY, WARM, "#bbb", "#ddd"]
        a.barh([n for _, n in cells][::-1], vals[::-1], color=cols[::-1])
        for y, v in enumerate(vals[::-1]):
            a.text(v + 1, y, f"{v:.0f}", va="center", fontsize=7)
        a.set_title(title, fontsize=9)
        a.set_xlim(0, 112)
        a.set_xlabel("held-out per-field accuracy (%)")
    fig.tight_layout()
    fig.savefig(OUT / "fig-probe.png", dpi=200)


def routing():
    rep = json.load(open(R / "diag/repair/d1/summary.json"))["routing"]["test"]
    led = json.load(open(R / "diag/repair/d1-ledger/summary.json"))["ledger"]["test"]["base"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    steps = list(range(1, 7))
    ax[0].plot(steps, [100 * v for v in rep["base"]["complete_by_step"]], "o-", color=WARM, label="baseline transition")
    ax[0].plot(steps, [100 * v for v in rep["ln+noise0.3"]["complete_by_step"]], "o-", color=INK, label="LayerNorm + state noise")
    ax[0].plot(steps, [100 * v for v in rep["ln+noise0.3"]["reset_by_step"]], "s--", color=GREY, label="same work, state reset")
    ax[0].axvspan(0.8, 3.2, color="#eef2f4", zorder=0)
    ax[0].set_title("Routing, fresh groups (trained on 1-3 steps)", fontsize=9)
    ax[1].plot(steps, [100 * v for v in led["complete_by_step"]], "o-", color=WARM, label="baseline transition")
    ax[1].plot(steps, [100 * v for v in led["reset_by_step"]], "s--", color=GREY, label="same work, state reset")
    ax[1].axvspan(0.8, 3.2, color="#eef2f4", zorder=0)
    ax[1].set_title("Ledger (d1 executor, 2,200 episodes per depth)", fontsize=9)
    for a in ax:
        a.set_xlabel("operations executed"); a.set_ylim(0, 105)
    ax[0].set_ylabel("complete-state accuracy (%)")
    ax[0].legend(fontsize=6.5, loc="lower left"); ax[1].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig-execution.png", dpi=200)


def memory():
    a = json.load(open(R / "memory/eval-a.json")); b = json.load(open(R / "memory/eval-b.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    steps = list(range(1, 7))
    ax[0].plot(steps, [100 * x["complete_state"] for x in a["six"]["by_step"]], "o-", color=WARM, label="arm A")
    ax[0].plot(steps, [100 * x["complete_state"] for x in b["six"]["by_step"]], "o-", color=INK, label="arm B (repair)")
    ax[0].axhline(50, color="#999", lw=0.7, ls=":"); ax[0].text(1.05, 52, "50% bar", fontsize=6.5, color="#777")
    ax[0].set_xlabel("operations executed (trained on 1-3)"); ax[0].set_ylabel("complete-state accuracy (%)")
    ax[0].set_title("Six-operation ledger cases (300, fresh groups)", fontsize=9); ax[0].legend(fontsize=7)
    p = b["panels"]["hp3"]
    names = ["normal", "boundary\nreset", "per-step\nreset", "snapshot\nonly", "first op\nonly", "noise\nmatched"]
    vals = [p[k + "_pair_success"] * 100 for k in ("normal", "boundary_reset", "per_step_reset", "snapshot_only", "depth1", "noise_matched")]
    ax[1].bar(names, vals, color=[INK, GREY, GREY, GREY, GREY, GREY])
    for i, v in enumerate(vals):
        ax[1].text(i, v + 1.2, f"{v:.0f}", ha="center", fontsize=7)
    ax[1].axhline(60, color="#999", lw=0.7, ls=":"); ax[1].text(5.45, 61.5, "60% bar", fontsize=6.5, ha="right", color="#777")
    ax[1].set_ylim(0, 70); ax[1].set_ylabel("both answers correct (%)")
    ax[1].set_title("Hidden-policy pairs, depth 3 (150 pairs, 24 groups)", fontsize=9)
    ax[1].tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig-memory.png", dpi=200)


if __name__ == "__main__":
    probe(); routing(); memory()
    print("figures written")
