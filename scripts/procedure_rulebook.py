"""Train and score R1 students on novel signal meanings, with a fixed learning-curve rule."""

import argparse
import random
import tempfile
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from loopqwen.data.rulebook import world
from loopqwen.io import read, save, digest
from loopqwen.store import Store
from loopqwen.v3 import features
from scripts.procedure_fit import target_loss, write, sync_cache, ask, RELEASE, STORE
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.middle_depth_budget import worker
from scripts.routing_successor import install
from scripts.native_pair_probe import fingerprint


def build():
    seen = set()
    for split, n in (("training", 1200), ("development", 32), ("evaluation", 64)):
        cases = []
        for i in range(n):
            depth = 1 + i % 2 if split != "evaluation" or i < 32 else 3
            j = i
            while True:
                w = world(split, j, depth)
                if not set(w["documents"]).intersection(seen):
                    break
                j += n
            seen.update(w["documents"])
            cases.append(w)
        save(ROOT / ("rules-" + split + ".json"), cases)


def model(f, arm):
    if arm == "base":
        return
    install(f.text)
    path = Path("adapters/routing-successor/k1.safetensors")
    if digest(path) != read(path.parent / "release.json")["k1"]["sha"]:
        raise ValueError(path)
    f.text.load_weights(str(path), strict=False)


def train(f, arm, horizon, guard, *, seed=None, time_target=None, supervise_paths=True):
    text, tok = f.text, f.tokenizer
    text.train()
    opt = optim.AdamW(learning_rate=1e-4, weight_decay=0)
    opt.init(text.trainable_parameters())
    store = Store(root=STORE)
    line = "p2/rules-" + arm
    if seed is not None:
        line += f"-seed{seed}"
    if not supervise_paths:
        line += "-answers"
    parent_line = line
    if time_target is not None:
        line += "-time"
    step = 0
    seconds = 0
    identity = dict(
        arm=arm,
        start=fingerprint(text.trainable_parameters()),
        config=digest(ROOT / "rulebook.json"),
        data=digest(ROOT / "rules-training.json"),
    )
    if not supervise_paths:
        identity["targets"] = "all-final-answers"
    if seed is not None:
        identity["replication"] = digest(ROOT / "rules-replication.json")
        identity["seed"] = seed
    resume_line = line
    if time_target is not None and not store.get_ref("lineages/" + line + "/latest"):
        resume_line = parent_line
    if store.get_ref("lineages/" + resume_line + "/latest"):
        gen = store.generations(resume_line)[0]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gen"
            store.materialize(gen["manifest"], p)
            meta = read(p / "state.json")
            if meta["identity"] != identity:
                raise ValueError("new rule training identity")
            step, seconds = meta["step"], meta["seconds"]
            text.load_weights(str(p / "adapter.safetensors"), strict=False)
            opt.state = tree_unflatten(
                list(mx.load(str(p / "optimizer.safetensors")).items())
            )
    vg = nn.value_and_grad(text, target_loss)
    items = read(ROOT / "rules-training.json")
    if seed is not None:
        random.Random(seed).shuffle(items)
    fit_records = (
        "rules-fit-time"
        if time_target is not None
        else ("rules-fit" if seed is None else f"rules-fit-{seed}")
    )
    if not supervise_paths:
        fit_records = "rules-fit-answers"
    stats = []
    while step < horizon and (time_target is None or seconds < time_target):
        w = items[step % len(items)]
        rng = random.Random(
            f"rule-use-{step}" if seed is None else f"rule-use-{seed}-{step}"
        )
        e, q = rng.randrange(2), rng.randrange(2)
        question = w["questions"][q]
        answer = w["answers"][e][q]
        if supervise_paths and step % 4 == 0:
            question = (
                question.removesuffix("FINAL:")
                + "Trace every station including the start.\nPath:"
            )
            answer = " -> ".join(w["paths"][e][q])
        doc, query, target = [
            tok.encode(s) for s in (w["documents"][e], question, " " + answer + "\n")
        ]
        mx.synchronize()
        t = time.monotonic()
        loss, g = vg(text, doc, query, target, 2 if arm == "w2" else 1, 1)
        g, norm = optim.clip_grad_norm(g, 1.0)
        opt.update(text, g)
        mx.eval(loss, norm, text.trainable_parameters(), opt.state)
        dt = time.monotonic() - t
        seconds += dt
        step += 1
        if not float(norm) < float("inf") or seconds > 900:
            raise ValueError("gradient or fit budget")
        stats.append(
            dict(
                step=step,
                id=w["id"],
                edition=e,
                query=q,
                loss=float(loss),
                norm=float(norm),
                seconds=dt,
                tokens=len(doc) + len(query) + len(target),
                targets=len(target),
            )
        )
        reached_time = time_target is not None and seconds >= time_target
        if step % 100 == 0 or reached_time:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                state = dict(identity=identity, step=step, seconds=seconds)
                save(p / "state.json", state)
                mx.save_safetensors(
                    str(p / "adapter.safetensors"),
                    dict(tree_flatten(text.trainable_parameters())),
                )
                mx.save_safetensors(
                    str(p / "optimizer.safetensors"), dict(tree_flatten(opt.state))
                )
                g = store.publish_generation(
                    line, step, {x.name: x for x in p.iterdir()}, state
                )
                save(
                    OUT / fit_records / f"{arm}-{step}.json",
                    dict(**state, manifest=g["manifest"], records=stats),
                )
            stats = []
        guard()
        if reached_time:
            break


def evaluate(f, arm, panel, guard, *, schedule=None):
    w, r = schedule if schedule is not None else (2 if arm == "w2" else 1, 1)
    f.text.eval()
    rows = []
    for item in read(ROOT / ("rules-" + panel + ".json")):
        results = []
        for e, doc in enumerate(item["documents"]):
            start = time.perf_counter()
            cache = write(f.text, f.tokenizer.encode(doc), w)
            sync_cache(cache)
            upfront = time.perf_counter() - start
            for q, question in enumerate(item["questions"]):
                pred = ask(
                    f.text, f.tokenizer, cache, w, r, f.tokenizer.encode(question)
                )
                gold = item["answers"][e][q]
                results.append(
                    dict(
                        edition=e,
                        query=q,
                        gold=gold,
                        write_seconds=upfront,
                        correct=pred["pick"] == gold,
                        **pred,
                    )
                )
                guard()
        rows.append(
            dict(
                id=item["id"],
                depth=item["depth"],
                complete=all(r["correct"] for r in results),
                results=results,
            )
        )
    return rows


def run():
    for horizon in (400, 800, 1200):
        promoted = False
        for arm in ("k1", "w2"):
            path = OUT / "rules-dev" / f"{arm}-{horizon}.json"
            if not path.exists():
                with worker(
                    "procedure", f"rules-{arm}-{horizon}", root=OUT, budgets=BUDGET
                ) as guard:
                    f = features.Frozen()
                    model(f, arm)
                    train(f, arm, horizon, guard)
                    rows = evaluate(f, arm, "development", guard)
                    save(path, rows)
                    del f
            rows = read(path)
            promoted |= sum(r["complete"] for r in rows) / len(rows) >= 0.60
        if promoted or horizon == 1200:
            break
    for arm in ("base", "r1", "k1", "w2"):
        path = OUT / "rules-eval" / (arm + ".json")
        if path.exists():
            continue
        with worker(
            "procedure", f"rules-final-{arm}", root=OUT, budgets=BUDGET
        ) as guard:
            f = features.Frozen()
            model(f, arm)
            if arm in ("k1", "w2"):
                store = Store(root=STORE)
                g = store.generations("p2/rules-" + arm)[0]
                if g["step"] != horizon:
                    raise ValueError("wrong selected horizon")
                with tempfile.TemporaryDirectory() as tmp:
                    import shutil

                    p = Path(tmp) / "gen"
                    store.materialize(g["manifest"], p)
                    delta = RELEASE / f"rules-{arm}.safetensors"
                    shutil.copyfile(p / "adapter.safetensors", delta)
                    f.text.load_weights(str(delta), strict=False)
                    save(
                        delta.with_suffix(".json"),
                        dict(
                            **read(p / "state.json"),
                            manifest=g["manifest"],
                            sha256=digest(delta),
                        ),
                    )
            save(path, evaluate(f, arm, "evaluation", guard))
            del f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "run"))
    a = p.parse_args()
    build() if a.action == "build" else run()
