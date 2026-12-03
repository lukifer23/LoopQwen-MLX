"""What is linearly accessible in the saved slot bank for a named future query?"""

import time
import re
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from loopqwen import episodic as mem
from loopqwen.data.procedure import world, VALUES
from loopqwen.io import read, save, digest
from loopqwen.v3 import features
from loopqwen.kernels.gdn_backend import select
from scripts.procedure_attempts import OUT, BUDGET
from scripts.procedure_fit import RELEASE
from scripts.procedure_bank import objectives
from scripts.middle_depth_budget import worker

NAMES = ("Ash", "Birch", "Cedar", "Elm", "Hazel", "Larch", "Maple", "Oak")
LABELS = list(VALUES) + ["unknown"]


def features_for(f, net, cohort, guard):
    banks = []
    names = []
    labels = []
    ids = []
    for w in cohort:
        for e, doc in enumerate(w["documents"]):
            bank = (
                net(mem.middle_rows(f.text, f.tokenizer.encode(doc)))
                .astype(mx.float32)
                .reshape(-1)
            )
            mx.eval(bank)
            for q, name in enumerate(w["names"]):
                initial = re.findall(
                    r"(?m)^" + name + r": (?:select|set to) ([A-H])\.", doc
                )
                banks.append(bank)
                names.append(NAMES.index(name))
                labels.append(
                    [
                        LABELS.index(initial[-1] if initial else "unknown"),
                        LABELS.index(w["answers"][e][q]),
                    ]
                )
                ids.append([w["id"], e, q])
            guard()
    return mx.stack(banks), mx.array(names), mx.array(labels), ids


def diagnose(f, guard):
    net = mem.EpisodicWriter(f.hidden_size)
    weights = RELEASE / "bank-paired.safetensors"
    if digest(weights) != read(weights.with_suffix(".json"))["sha256"]:
        raise ValueError(weights)
    net.load_weights(str(weights))
    results = {}
    training = [world("linear-readout-train", i, "single") for i in range(192)]
    valid = [world("linear-readout-eval", i, "single") for i in range(64)]
    x, nd, y, _ = features_for(f, net, training, guard)
    z, nv, t, ids = features_for(f, net, valid, guard)
    mean = x.mean(0)
    scale = mx.maximum(x.std(0), 0.001)
    x = (x - mean) / scale
    z = (z - mean) / scale
    for col, task in enumerate(("initial", "consequence")):
        mx.random.seed(63219)

        class Readout(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = mx.zeros((len(NAMES), x.shape[1], len(LABELS)))
                self.bias = mx.zeros((len(NAMES), len(LABELS)))

            def __call__(self, banks, keys):
                return (banks[:, None, :] @ self.weight[keys])[:, 0] + self.bias[keys]

        model = Readout()
        vg = nn.value_and_grad(
            model,
            lambda model, feat, n, labels: nn.losses.cross_entropy(
                model(feat, n), labels
            ).mean(),
        )
        opt = optim.AdamW(learning_rate=0.0005, weight_decay=0.1)
        start = time.perf_counter()
        for step in range(320):
            idx = mx.random.randint(0, x.shape[0], (32,))
            loss, g = vg(model, x[idx], nd[idx], y[idx, col])
            opt.update(model, g)
            mx.eval(loss, model.parameters(), opt.state)
            guard()
        pick = mx.argmax(model(z, nv), axis=1).tolist()
        null = mx.argmax(model(mx.zeros_like(z), nv), axis=1).tolist()
        actual = t[:, col].tolist()
        results[task] = dict(
            correct=sum(a == b for a, b in zip(pick, actual)),
            no_document=sum(a == b for a, b in zip(null, actual)),
            n=len(actual),
            seconds=time.perf_counter() - start,
            rows=[
                dict(id=id_, pick=p, gold=g, blank=n)
                for id_, p, g, n in zip(ids, pick, actual, null)
            ],
        )
    # Independent per-term gradient scales through the actual frozen reader on one material edit.
    select(f.model, "native")
    w = valid[0]
    editions = [
        mem.middle_rows(f.text, f.tokenizer.encode(doc)) for doc in w["documents"]
    ]
    mx.eval(editions)
    f.text.train()
    q = [f.tokenizer.encode(s) for s in w["questions"]]
    a = [
        [f.tokenizer.encode(" " + s + "\n") for s in edition]
        for edition in w["answers"]
    ]
    gradients = []
    for idx, coefficient in enumerate((1.0, 0.2, 0.05)):
        fn = nn.value_and_grad(
            net, lambda model: objectives(model, f.text, editions, q, a)[idx]
        )
        value, g = fn(net)
        norm = float(
            mx.sqrt(sum((v.astype(mx.float32) ** 2).sum() for _, v in tree_flatten(g)))
        )
        gradients.append(
            dict(
                term=idx,
                value=float(value),
                coefficient=coefficient,
                raw_norm=norm,
                weighted_norm=coefficient * norm,
            )
        )
    save(
        OUT / "bank-diagnosis.json",
        dict(readouts=results, gradient_world=w["id"], gradients=gradients),
    )


if __name__ == "__main__":
    with worker("procedure", "bank-diagnosis", root=OUT, budgets=BUDGET) as guard:
        diagnose(features.Frozen(), guard)
