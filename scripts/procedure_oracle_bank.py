"""Diagnostic upper bound on reader controllability using forbidden future-answer labels."""

import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from loopqwen import episodic as mem
from loopqwen.io import read, save, digest
from loopqwen.kernels.gdn_backend import select
from loopqwen.v3.features import Frozen
from scripts.procedure_attempts import OUT, ROOT, BUDGET
from scripts.procedure_fit import RELEASE
from scripts.procedure_bank import BANKS
from scripts.middle_depth_budget import worker


def run(f, guard):
    model = f.text
    model.freeze()
    select(f.model, "native")
    net = mem.EpisodicWriter(f.hidden_size)
    weights = RELEASE / "bank-paired.safetensors"
    sha = digest(weights)
    net.load_weights(str(weights))
    net.freeze()
    net.eval()
    records = []
    public = read(ROOT / "bank-public-queries.json")
    for i, w in enumerate(read(ROOT / "development.json")[:8]):
        for e, label in enumerate(public[i]["paths"]):
            state = mem.restore_bank(BANKS / "paired" / (label + ".safetensors"), sha)
            q = [f.tokenizer.encode(x) for x in w["questions"]]
            a = [f.tokenizer.encode(" " + x + "\n") for x in w["answers"][e]]
            original = state
            model.eval()
            before = [mem.generate(model, f.tokenizer, net, state, ids) for ids in q]
            enrolled = [
                r
                for r in read(OUT / "bank-read" / "paired" / f"{i:02}.json")
                if r["mode"] == "own" and r["edition"] == e
            ]
            if [r["ids"] for r in enrolled] != [r["ids"] for r in before]:
                raise ValueError("initial reader output differs")
            model.train()

            def objective(raw):
                total = mx.array(0.0)
                for ids, target in zip(q, a, strict=True):
                    h = mem.read_prefix(
                        model, net, raw.astype(mx.bfloat16), ids + target[:-1]
                    )[:, len(ids) - 1 :]
                    total += nn.losses.cross_entropy(
                        mem.project(model, h).astype(mx.float32), mx.array([target])
                    ).mean()
                return total / len(q)

            vg = mx.value_and_grad(objective)
            bank = original.astype(mx.float32)
            opt = optim.Adam(learning_rate=0.02)
            curve = []
            start = time.perf_counter()
            for step in range(24):
                loss, g = vg(bank)
                bank = opt.apply_gradients({"bank": g}, {"bank": bank})["bank"]
                mx.eval(loss, bank, opt.state)
                curve.append(float(loss))
                guard()
            duration = time.perf_counter() - start
            model.eval()
            state = bank.astype(mx.bfloat16)
            after = [mem.generate(model, f.tokenizer, net, state, ids) for ids in q]
            alt = [
                f.tokenizer.encode(
                    "Give the final dial setting for " + name + ".\nAnswer:"
                )
                for name in w["names"]
            ]
            paraphrase = [
                mem.generate(model, f.tokenizer, net, state, ids) for ids in alt
            ]
            records.append(
                dict(
                    world=w["id"],
                    edition=e,
                    gold=w["answers"][e],
                    original=before,
                    optimized=after,
                    paraphrase=paraphrase,
                    loss=curve,
                    seconds=duration,
                    changed_values=int((state != original).sum()),
                )
            )
    save(
        OUT / "oracle-bank.json",
        dict(
            rows=records,
            scope="Diagnostic only. The bank saw both correct answers during per-edition optimization. All reader weights are frozen. Paraphrase uses the same two semantic questions.",
        ),
    )


if __name__ == "__main__":
    with worker("procedure", "oracle-bank-control", root=OUT, budgets=BUDGET) as guard:
        run(Frozen(), guard)
