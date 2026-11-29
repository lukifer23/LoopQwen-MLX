"""Fit only the v2 parameters. Restore at the same data and deterministic RNG cursor."""

import argparse
import math
import signal
from pathlib import Path
from time import monotonic

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_map

from loopqwen.evaluation.mechanism import unpack
from loopqwen.identity import fingerprint
from loopqwen.io import digest, read, save
from loopqwen.ordinary_model import ordinary
from loopqwen.training.optimizers import optimizer
from loopqwen.v2 import PARENT, install
from scripts.loopqwen_v2_common import MODELS, REPORT, RUN, SEED, SPEC, charged, parent
from scripts.loopqwen_v2_data import DATA
from scripts.middle_depth_fit import checkpoint, feature, restore

BASE_SHA = "98a608c74cfb5ca1beb41c33f76dfd119e5e69eeefabda089eb2c077eac23617"


def teacher_indices(y):
    n = len(y)
    return sorted({i * (n - 1) // 7 for i in range(8)})


def teacher_path(source):
    return RUN / "teacher" / (digest(source / "rows.json.gz") + ".safetensors")


def teach(source):
    path = teacher_path(source)
    report = REPORT / (source.name + "-teacher.json")
    if path.exists() and report.exists() and digest(path) == read(report)["weights"]:
        return
    rows = unpack(source / "rows.json.gz")
    used = sorted(set(read(source / "order.json")))
    with charged("fit", "teacher/" + source.name) as guard:
        model, _, _ = ordinary(MODELS / "base", require_release=True)
        model.eval()
        states = {}
        for i in used:
            row = rows[i]
            if row["bucket"] != "ordinary":
                continue
            guard()
            positions = mx.array(teacher_indices(row["y"])) + len(row["p"]) - 1
            ids = mx.array([row["p"] + row["y"][:-1]])
            states[str(i)] = model.hidden(ids)[0, positions]
            mx.eval(states[str(i)])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(temp), states)
        temp.replace(path)
        save(
            report,
            dict(
                rows=len(states),
                positions=sum(v.shape[0] for v in states.values()),
                weights=digest(path),
                base=BASE_SHA,
                data=digest(source / "rows.json.gz"),
            ),
        )


def objective(
    model, anchor, targets, start, depth, neg, indices, teacher_logp, margin_weight
):
    first = model.shared_block(anchor)
    state = first
    if depth == 2:
        entry = (first + model.effective_alpha() * (anchor - first)).astype(first.dtype)
        state = model.merge_visits(first, model.shared_block(entry))
    logits = model.project(model.suffix(state)[:, start:])[0].astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, targets).mean()
    if neg:
        pos, foil = zip(*neg)
        ix = mx.array(pos)
        ce = (
            ce
            + margin_weight
            * nn.softplus(
                1 + logits[ix, mx.array(foil)] - logits[ix, targets[ix]]
            ).mean()
        )
    if teacher_logp is not None:
        logp = nn.log_softmax(logits[indices], axis=-1)
        ce = ce + 0.08 * mx.mean(
            mx.sum(mx.exp(teacher_logp) * (teacher_logp - logp), axis=-1)
        )
    return ce


def validate():
    for name in ("architecture", "restart"):
        if not read(REPORT / (name + ".json"))["passed"]:
            raise ValueError(name)
    for k in (1, 2):
        record = read(REPORT / "cli" / f"qualification-k{k}.json")
        if not any(
            "observation" in t or "observations" in t for t in record["result"]["turns"]
        ):
            raise ValueError("Missing live CLI callback")


def run(source, branch, seed, until=None):
    validate()
    lock = read(REPORT / "design.json")
    if not lock["planning_complete"]:
        raise ValueError("Design pilot unfinished")
    plan = read(source / "manifest.json")
    if plan["rows"] != digest(source / "rows.json.gz") or plan["order"] != digest(
        source / "order.json"
    ):
        raise ValueError("Changed fitted material")
    order = read(source / "order.json")
    rows = unpack(source / "rows.json.gz")
    stop = len(order) if until is None else min(len(order), until)
    folder = RUN / branch / str(seed)
    table = teacher_path(source)
    teacher_id = read(REPORT / (source.name + "-teacher.json"))["weights"]
    assert digest(table) == teacher_id
    spec = read(source / "fit.json")
    batch = spec["batch"]
    steps = math.ceil(len(order) / batch)
    feature_id = fingerprint(
        [
            BASE_SHA,
            12,
            "native/train/v2",
            digest(Path("loopqwen/kernels/gdn_backend.py")),
        ]
    )
    ident = dict(
        donor="base",
        parent=PARENT,
        seed=seed,
        data=plan["rows"],
        order=plan["order"],
        spec=digest(SPEC),
        fit=digest(source / "fit.json"),
        trainer=digest(Path(__file__)),
        architecture=digest(Path("loopqwen/v2.py")),
        design=digest(REPORT / "design.json"),
        teacher=teacher_id,
        feature=feature_id,
        branch=branch,
    )
    interrupted = False

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    with charged("fit", "screen/" + branch) as guard:
        charged_so_far = sum(
            r["seconds"]
            for p in (REPORT / "charges").glob("*.json")
            if (r := read(p))["stage"] == "fit"
        )
        budget = 4 * 3600 - charged_so_far
        began = monotonic()
        teacher = mx.load(str(table))
        assistant = parent()
        model = install(assistant._tool_model, 2, seed)
        model.train()
        opt = optimizer(
            dict(
                learning_rate=spec["lr"],
                weight_decay=0.01,
                warmup_fraction=0.05,
                steps=steps,
                schedule="cosine",
            )
        )
        grad = nn.value_and_grad(model, objective)
        step, log = (
            restore(folder, model, opt, ident)
            if (folder / "latest.json").exists()
            else (0, [])
        )
        saved = step

        def persist():
            nonlocal saved
            if step > saved:
                checkpoint(folder, model, opt, step, ident, log, seed, 2)
                saved = step

        try:
            while step * batch < stop:
                guard(force=True)
                if monotonic() - began >= budget:
                    raise InterruptedError("Combined screen fit ceiling")
                if interrupted:
                    raise InterruptedError("Signal")
                mx.random.seed(seed + step)
                ix = order[step * batch : min((step + 1) * batch, len(order))]
                values = []
                accum = None
                tick = monotonic()
                for i in ix:
                    r = rows[i]
                    anchor, _ = feature(model, r, feature_id)
                    mx.eval(anchor)
                    indices = mx.array(teacher_indices(r["y"]))
                    logp = None
                    if r["bucket"] == "ordinary":
                        logp = nn.log_softmax(
                            model.project(teacher[str(i)]).astype(mx.float32), axis=-1
                        )
                        mx.eval(logp)
                    for depth in (1, 2):
                        guard()
                        val, g = grad(
                            model,
                            anchor,
                            mx.array(r["y"]),
                            len(r["p"]) - 1,
                            depth,
                            r["negatives"],
                            indices,
                            logp,
                            spec["margin"],
                        )
                        g = tree_map(lambda v: v / (2 * len(ix)), g)
                        accum = (
                            g
                            if accum is None
                            else tree_map(lambda a, b: a + b, accum, g)
                        )
                        mx.eval(val, accum)
                        values.append(val.item())
                clipped, norm = optim.clip_grad_norm(accum, 1.0)
                magnitude = norm.item()
                if not all(map(math.isfinite, values)) or not 0 < magnitude < math.inf:
                    raise FloatingPointError("Nonfinite fit")
                guard(force=True)
                opt.update(model, clipped)
                mx.eval(model.trainable_parameters(), opt.state)
                step += 1
                log.append(
                    dict(
                        step=step,
                        rows=ix,
                        loss=values,
                        norm=magnitude,
                        seconds=monotonic() - tick,
                        peak=mx.get_peak_memory(),
                    )
                )
                if step % 32 == 0 or step * batch >= stop:
                    persist()
                    print(branch, step, "/", steps, round(magnitude, 3), flush=True)
        finally:
            persist()
        if step == steps:
            pointer = read(folder / "latest.json")
            save(
                REPORT / (branch + "-fit.json"),
                dict(
                    completed=True,
                    state=pointer,
                    identity=ident,
                    steps=step,
                    positions=plan["positions"],
                    checkpoint=str(folder / pointer["path"]),
                    trainable=sum(
                        v.size for _, v in tree_flatten(model.trainable_parameters())
                    ),
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("teacher", "fit"))
    p.add_argument("--source", type=Path, default=DATA)
    p.add_argument("--branch", default="screen")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--until-rows", type=int)
    a = p.parse_args()
    validate()
    if a.action == "teacher":
        teach(a.source)
    else:
        run(a.source, a.branch, a.seed, a.until_rows)
