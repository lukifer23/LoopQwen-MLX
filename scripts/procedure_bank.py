"""Fit the episodic interface and run isolated writer and reader processes."""

import argparse
import math
import random
import tempfile
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from loopqwen import episodic as mem
from loopqwen.data.procedure import world, FAMILIES
from loopqwen.data.procedure_amendments import training_group
from loopqwen.io import digest, read, save
from loopqwen.kernels.gdn_backend import select
from loopqwen.store import Store
from loopqwen.v3 import features
from scripts.middle_depth_budget import worker
from scripts.native_pair_probe import fingerprint
from scripts.procedure_attempts import BUDGET, ROOT, OUT
from scripts.procedure_fit import RELEASE, STORE

BANKS = Path("outputs/procedure-p1-banks")


def objectives(writer, text, editions, questions, labels, *, dense=False):
    losses = []
    logp = []
    for e, chunks in enumerate(editions):
        bank = None if dense else writer(chunks)
        currents = []
        for q, query in enumerate(questions):
            answer = labels[e][q]
            if isinstance(writer, mem.CoefficientWriter):
                h = writer.conditioned(text, bank, query + answer[:-1])[
                    :, len(query) - 1 :
                ]
            elif dense:
                seq = chunks + query + answer[:-1]
                h = text.model(mx.array([seq]))[:, len(chunks) + len(query) - 1 :]
            else:
                h = mem.read_prefix(text, writer, bank, query + answer[:-1])[
                    :, len(query) - 1 :
                ]
            lg = mem.project(text, h).astype(mx.float32)
            losses.append(nn.losses.cross_entropy(lg, mx.array([answer])).mean())
            currents.append(nn.log_softmax(lg[0, 0]))
        logp.append(currents)
    change = []
    stable = []
    for q in range(2):
        a, b = labels[0][q][0], labels[1][q][0]
        x, y = logp[0][q], logp[1][q]
        if a != b:
            change.extend(
                [mx.maximum(0, 1 - x[a] + x[b]), mx.maximum(0, 1 - y[b] + y[a])]
            )
        else:
            stable.append(((mx.exp(x) - mx.exp(y)) * (x - y)).sum() * 0.5)
    return (
        sum(losses) / len(losses),
        sum(change, mx.array(0.0)) / max(1, len(change)),
        sum(stable, mx.array(0.0)) / max(1, len(stable)),
    )


def fit(f, arm, guard):
    tok, text = f.tokenizer, f.text
    select(f.model, "native")
    text.freeze()
    mx.random.seed(62821)
    dense = arm.startswith("dense-")
    if dense:
        from scripts.routing_successor import install

        install(text)
        writer = text
    else:
        writer = (
            mem.CoefficientWriter if arm == "basis-paired" else mem.EpisodicWriter
        )(f.hidden_size)
    opt = optim.AdamW(learning_rate=3e-4, weight_decay=0)
    opt.init(writer.trainable_parameters())
    identity = dict(
        base=f.revision,
        initial=fingerprint(writer.trainable_parameters()),
        config=digest(ROOT / "bank-pilot.json"),
        family=digest(Path("loopqwen/data/procedure.py")),
        arm=arm,
    )
    if "operands" in arm:
        identity["supervision"] = digest(ROOT / "bank-operands.json")
        identity["renderer"] = digest(Path("loopqwen/data/procedure_amendments.py"))

    def loss_fn(model, editions, questions, labels):
        ce, change, stay = objectives(
            model, text, editions, questions, labels, dense=dense
        )
        return ce + (0.2 * change + 0.05 * stay if arm.endswith("paired") else 0)

    vg = nn.value_and_grad(writer, loss_fn)
    store = Store(root=STORE)
    line = "p1/bank-" + arm
    step = 0
    duration = 0.0
    if store.get_ref("lineages/" + line + "/latest"):
        gen = store.generations(line)[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen"
            store.materialize(gen["manifest"], path)
            state = read(path / "state.json")
            if state["identity"] != identity:
                raise ValueError("wrong bank lineage")
            step, duration = state["step"], state["seconds"]
            writer.load_weights(str(path / "weights.safetensors"), strict=not dense)
            opt.state = tree_unflatten(
                list(mx.load(str(path / "optimizer.safetensors")).items())
            )
    records = []
    while step < 96:
        start = time.perf_counter()
        w = (
            training_group(step)
            if "operands" in arm
            else world("bank-training", step, FAMILIES[step % 6])
        )
        text.eval()
        if dense:
            editions = [tok.encode(doc) for doc in w["documents"]]
        else:
            editions = [
                mem.middle_rows(text, tok.encode(doc)) for doc in w["documents"]
            ]
            mx.eval(editions)
        q = [tok.encode(x) for x in w["questions"]]
        a = [[tok.encode(" " + v + "\n") for v in pair] for pair in w["answers"]]
        text.train()
        loss, grad = vg(writer, editions, q, a)
        grad, norm = optim.clip_grad_norm(grad, 1)
        opt.update(writer, grad)
        mx.eval(loss, norm, writer.trainable_parameters(), opt.state)
        dt = time.perf_counter() - start
        duration += dt
        if duration > (180 if "operands" in arm else 1800) or not all(
            math.isfinite(float(x)) for x in (loss, norm)
        ):
            raise ValueError("fit limit or nonfinite update")
        step += 1
        records.append(
            dict(step=step, id=w["id"], loss=float(loss), norm=float(norm), seconds=dt)
        )
        if step % 24 == 0:
            state = dict(step=step, seconds=duration, identity=identity)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                mx.save_safetensors(
                    str(p / "weights.safetensors"),
                    dict(tree_flatten(writer.trainable_parameters())),
                )
                mx.save_safetensors(
                    str(p / "optimizer.safetensors"), dict(tree_flatten(opt.state))
                )
                save(p / "state.json", state)
                gen = store.publish_generation(
                    line, step, {x.name: x for x in p.iterdir()}, state
                )
                save(
                    OUT / "bank-fit" / f"{arm}-{step}.json",
                    dict(**state, records=records, manifest=gen["manifest"]),
                )
                if step == 96:
                    target = RELEASE / f"bank-{arm}.safetensors"
                    mx.save_safetensors(
                        str(target), dict(tree_flatten(writer.trainable_parameters()))
                    )
                    save(
                        RELEASE / f"bank-{arm}.json",
                        dict(**state, sha256=digest(target), manifest=gen["manifest"]),
                    )
            records = []
            print(arm, step, duration, flush=True)
        guard()


def prepare():
    panel = read(ROOT / "development.json")[:16]
    writer = []
    reader = []
    for i, w in enumerate(panel):
        paths = []
        for e, doc in enumerate(w["documents"]):
            # Opaque identifiers, independent of answers. Kept outside the tensor archive.
            label = random.Random(f"source-id/{i}/{e}").randbytes(16).hex()
            writer.append(dict(label=label, document=doc))
            paths.append(label)
        reader.append(dict(paths=paths, questions=w["questions"]))
    save(ROOT / "bank-write.json", writer)
    save(ROOT / "bank-public-queries.json", reader)


def evaluate(f, arm, action, guard):
    text, tok = f.text, f.tokenizer
    writer = (mem.CoefficientWriter if arm == "basis-paired" else mem.EpisodicWriter)(
        f.hidden_size
    )
    path = RELEASE / f"bank-{arm}.safetensors"
    sha = digest(path)
    if sha != read(path.with_suffix(".json"))["sha256"]:
        raise ValueError("stale bank adapter")
    writer.load_weights(str(path))
    writer.eval()
    text.eval()
    records = []
    if action == "write":
        for row in read(ROOT / "bank-write.json"):
            p = BANKS / arm / (row["label"] + ".safetensors")
            start = time.perf_counter()
            bank = writer(mem.middle_rows(text, tok.encode(row["document"])))
            mx.eval(bank)
            wrote = time.perf_counter()
            h = mem.publish_bank(p, bank, sha, basis=arm == "basis-paired")
            records.append(
                dict(
                    label=row["label"],
                    sha=h,
                    raw=bank.nbytes,
                    serialized=p.stat().st_size,
                    write_seconds=wrote - start,
                    save_seconds=time.perf_counter() - wrote,
                )
            )
            guard()
    else:
        panel = read(ROOT / "bank-public-queries.json")
        for i, row in enumerate(panel):
            for e, local in enumerate(row["paths"]):
                for mode in ("own", "donor", "zero", "permute", "unrelated"):
                    label = {
                        "donor": row["paths"][1 - e],
                        "unrelated": panel[(i + 1) % len(panel)]["paths"][e],
                    }.get(mode, local)
                    start = time.perf_counter()
                    bank = mem.restore_bank(
                        BANKS / arm / (label + ".safetensors"),
                        sha,
                        basis=arm == "basis-paired",
                    )
                    if mode == "zero":
                        bank = mx.zeros_like(bank)
                    elif mode == "permute":
                        bank = bank[::-1]
                    mx.eval(bank)
                    restored = time.perf_counter() - start
                    for q, question in enumerate(row["questions"]):
                        start = time.perf_counter()
                        pred = mem.generate(
                            text, tok, writer, bank, tok.encode(question)
                        )
                        records.append(
                            dict(
                                world=i,
                                edition=e,
                                query=q,
                                mode=mode,
                                bank=label,
                                restore_seconds=restored,
                                seconds=time.perf_counter() - start,
                                **pred,
                            )
                        )
                        guard()
            save(OUT / "bank-read" / arm / f"{i:02}.json", records)
            records = []
    if action == "write":
        save(OUT / f"bank-write-{arm}.json", records)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "fit", "write", "read"))
    p.add_argument(
        "--arm",
        choices=(
            "answer",
            "paired",
            "dense-answer",
            "dense-paired",
            "basis-paired",
            "operands-paired",
            "dense-operands-paired",
        ),
        default="answer",
    )
    a = p.parse_args()
    if a.arm.startswith("dense-") and a.action not in ("fit", "prepare"):
        p.error("use the full-source evaluator for dense controls")
    if a.action == "prepare":
        prepare()
        return
    with worker(
        "procedure", f"bank-{a.action}-{a.arm}", root=OUT, budgets=BUDGET
    ) as guard:
        f = features.Frozen()
        if a.action == "fit":
            fit(f, a.arm, guard)
        else:
            evaluate(f, a.arm, a.action, guard)


if __name__ == "__main__":
    main()
