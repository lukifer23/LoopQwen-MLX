"""Train one recurrent decoder on publisher preferences, actual errors, and retained language."""

import argparse
import math
import random
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from loopqwen.episodic import project
from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from loopqwen.research.paired_solutions import preference_terms
from loopqwen.store import Store
from scripts.generalist_distill import PACK, corpus, objective, positions
from scripts.generalist_fit import BUDGET, RELEASE, STORE
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta


def summed_nll(model, tokens, labels, start):
    states = model.hidden(tokens)[0, start:]
    logits = project(model.text, states).astype(mx.float32)
    return nn.losses.cross_entropy(logits, labels).sum()


def sequence(p, a):
    return mx.array([p + a[:-1]]), mx.array(a), len(p) - 1


def schedule(parent, miner, seed):
    pub = DATA / "preferences-train.jsonl"
    mine = DATA / ("mined-" + miner + ".json")
    fixed = read(ROOT / "preference-data.json")["splits"]["train"]
    if (
        digest(pub) != fixed["sha256"]
        or digest(mine) != read(OUT / "mining" / (miner + ".json"))["data"]
    ):
        raise ValueError("Preference corpus changed")
    public = list(lines(pub))
    mined = read(mine)
    if len({r["id"] for r in public}) != len(public) or len(
        {r["id"] for r in mined}
    ) != len(mined):
        raise ValueError("Duplicate preference ID")
    buckets = {}
    for row in mined:
        if row["student_correct"] == (row["rejected"] is None):
            buckets.setdefault((row["source"], row["student_correct"]), []).append(row)
        else:
            raise ValueError(row["id"])
    if not any(not c for f, c in buckets) or not any(c for f, c in buckets):
        raise ValueError(
            "Mining yielded no verified correct or no verified incorrect actual answers"
        )
    # Source selection must reproduce the fit which supplied the public release.
    rng = random.Random(27211 + 12031)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    tags = sorted(buckets)
    streams = corpus()[:4096]
    prose = [i for i, r in enumerate(streams) if r["teacher"] == "base"]
    reasoning = [
        i
        for i, r in enumerate(streams)
        if r["family"]
        in {"checked-report", "checked-math", "grounded-inference", "explained-science"}
    ]
    rng.shuffle(prose)
    rng.shuffle(reasoning)
    # Preserve balance of all four publisher sources within each eight-pair block.
    for i in range(0, len(public), 8):
        block = public[i : i + 8]
        rng.shuffle(block)
        public[i : i + 8] = block
    rows = []
    for i in range(len(public) // 2):
        key = tags[i % len(tags)]
        pool = buckets[key]
        local = pool[(i // len(tags)) % len(pool)]
        anch = prose if i % 2 else reasoning
        j = anch[(i // 2) % len(anch)]
        rows.extend(
            [
                ("public", public[2 * i]),
                ("public", public[2 * i + 1]),
                ("mined", local),
                ("anchor", dict(streams[j], index=j, id=streams[j]["prompt_hash"])),
            ]
        )
    ident = {
        "parent": digest(RELEASE / (parent + ".safetensors")),
        "miner": miner,
        "mined": digest(mine),
        "public": digest(pub),
        "seed": seed,
        "algorithm": digest(Path(__file__)),
        "design": digest(ROOT / "preference-study.md"),
        "runtime": digest(Path("loopqwen/generalist.py")),
        "anchor_corpus": read(ROOT / "distill-data.json")["sha256"],
        "anchor_design": digest(ROOT / "distillation.json"),
    }
    if seed == 12031:
        # The registered migration verifies every row and the unchanged training
        # functions before allowing the original optimizer and reference identities.
        migration = read(ROOT / "preference-schedule-migration.json")
        if ident["algorithm"] == migration["validated_algorithm"]:
            ident["algorithm"] = migration["original_algorithm"]
    else:
        # Permute the same exposures inside each released horizon. Keep the
        # public/public/mined/anchor cycle and alternating rehearsal teachers.
        for start in range(0, len(rows), PACK):
            strata = {}
            for i, (kind, row) in enumerate(rows[start : start + PACK], start):
                key = (kind, row.get("teacher") if kind == "anchor" else None)
                strata.setdefault(key, []).append(i)
            order = random.Random(f"preference-order/{seed}/{start}")
            for indices in strata.values():
                exposures = [rows[i] for i in indices]
                order.shuffle(exposures)
                for i, exposure in zip(indices, exposures, strict=True):
                    rows[i] = exposure
    return rows, ident


def refs(root, start, rows, model, ident, guard):
    dest = root / f"{start:05}.json"
    if dest.exists():
        old = read(dest)
        if old["identity"] != ident:
            raise ValueError(dest)
        return
    values = {}
    begin = time.monotonic()
    for kind, r in rows:
        if kind != "anchor" and r.get("rejected") is not None and r["id"] not in values:
            values[r["id"]] = [
                float(summed_nll(model, *sequence(r["p"], r[s])))
                for s in ("chosen", "rejected")
            ]
            guard()
    save(dest, {"identity": ident, "nll": values, "seconds": time.monotonic() - begin})


def run(stage, parent, miner, seed, until):
    rows, ident = schedule(parent, miner, seed)
    if until <= 0 or until % PACK or until > len(rows):
        raise ValueError(until)
    tag = f"preference-{seed}"
    line = "generalist/" + tag
    root = OUT / "preference-reference" / tag
    store = Store(root=STORE)
    with worker("fit", f"{tag}-{stage}-{until}", root=OUT, budgets=BUDGET) as guard:
        model, _ = load_native(
            candidate=True, weights=RELEASE / (parent + ".safetensors")
        )
        if stage == "reference":
            for i in range(0, until, PACK):
                refs(root, i, rows[i : i + PACK], model, ident, guard)
            return
        model.train()
        opt = optim.AdamW(
            learning_rate=optim.linear_schedule(1.5e-6, 1.5e-5, 48), weight_decay=0.01
        )
        opt.init(model.trainable_parameters())
        nll_grad = nn.value_and_grad(model, summed_nll)
        anchor_grad = nn.value_and_grad(model, objective)
        cursor = 0
        total = 0.0
        if store.get_ref("lineages/" + line + "/latest"):
            gen = store.generations(line)[0]
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "gen"
                store.materialize(gen["manifest"], d)
                s = read(d / "state.json")
                if s["identity"] != ident:
                    raise ValueError("Preference resume identity changed")
                model.load_weights(str(d / "adapter.safetensors"), strict=False)
                opt.state = tree_unflatten(
                    list(mx.load(str(d / "optimizer.safetensors")).items())
                )
                cursor, total = s["updates"], s["seconds"]
                if int(opt.state["step"]) != cursor:
                    raise ValueError("Optimizer cursor differs")
        soft = {}
        for start in range(cursor, until, PACK):
            reference = read(root / f"{start:05}.json")
            if reference["identity"] != ident:
                raise ValueError("Wrong reference distribution")
            records = []
            for k, (kind, r) in enumerate(rows[start : start + PACK], start):
                begin = time.monotonic()
                margin = None
                if kind == "anchor":
                    j = r["index"]
                    offset = j // PACK * PACK
                    if offset not in soft:
                        cache = DATA / "soft" / f"{offset:05}.safetensors"
                        meta = read(OUT / "soft" / f"{offset:05}.json")
                        if (
                            digest(cache) != meta["sha256"]
                            or meta["design"] != ident["anchor_design"]
                            or meta["data"] != ident["anchor_corpus"]
                        ):
                            raise ValueError(cache)
                        soft[offset] = mx.load(str(cache))
                    bank = soft[offset]
                    h, t = positions(r)
                    p, a = r["p"], r["a"]
                    loss, grad = anchor_grad(
                        model,
                        mx.array([p + a[:-1]]),
                        mx.array([len(p) - 1 + v for v in h]),
                        mx.array([a[v] for v in h]),
                        mx.array(t),
                        bank[f"{j - offset}.ids"],
                        bank[f"{j - offset}.mass"],
                        mx.array(1.2 if r["teacher"] == "base" else 0.35),
                    )
                    tokens = len(h)
                else:
                    a = r["chosen"]
                    p = r["p"]
                    good, gg = nll_grad(model, *sequence(p, a))
                    mx.eval(good, gg)
                    tokens = len(a)
                    if r["rejected"] is None:
                        loss = float(good) / len(a)
                        grad = tree_map(lambda g, n=tokens: g / n, gg)
                    else:
                        b = r["rejected"]
                        bad, gb = nll_grad(model, *sequence(p, b))
                        mx.eval(bad, gb)
                        old = reference["nll"][r["id"]]
                        pref, slope = preference_terms(
                            float(good), float(bad), old, 0.04
                        )
                        margin = 0.04 * ((old[0] - float(good)) - (old[1] - float(bad)))
                        loss = pref + 0.25 * float(good) / len(a)
                        grad = tree_map(
                            lambda u, v, positive=slope + 0.25 / tokens, negative=slope: (
                                positive * u - negative * v
                            ),
                            gg,
                            gb,
                        )
                        tokens += len(b)
                grad, norm = optim.clip_grad_norm(grad, 1.0)
                mx.eval(grad, norm)
                if not math.isfinite(float(loss) + float(norm)):
                    raise ValueError("Nonfinite preference update")
                opt.update(model, grad)
                mx.eval(opt.state, model.trainable_parameters())
                dt = time.monotonic() - begin
                total += dt
                records.append(
                    {
                        "step": k + 1,
                        "id": r["id"],
                        "kind": kind,
                        "family": r.get("source", r.get("family")),
                        "tokens": tokens,
                        "loss": float(loss),
                        "relative_margin": margin,
                        "seconds": dt,
                    }
                )
                guard()
            cursor = start + PACK
            meta = {
                "identity": ident,
                "updates": cursor,
                "seconds": total,
                "gate": float(mx.tanh(model.gate)),
            }
            with tempfile.TemporaryDirectory() as scratch:
                d = Path(scratch)
                save(d / "state.json", meta)
                for name, params in (
                    ("adapter", model.trainable_parameters()),
                    ("optimizer", opt.state),
                ):
                    mx.save_safetensors(
                        str(d / (name + ".safetensors")), dict(tree_flatten(params))
                    )
                gen = store.publish_generation(
                    line, cursor, {p.name: p for p in d.iterdir()}, meta
                )
                if cursor in (512, 2048, 4096):
                    publish_delta(
                        d / "adapter.safetensors",
                        RELEASE / f"{tag}-{cursor}.safetensors",
                        meta,
                        gen["manifest"],
                    )
                save(
                    OUT / "preference-fit" / f"{seed}-{cursor}.json",
                    {**meta, "manifest": gen["manifest"], "records": records},
                )
            print(cursor, total, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("reference", "fit"))
    cli.add_argument("--parent", required=True)
    cli.add_argument("--miner", required=True)
    cli.add_argument("--seed", type=int, default=12031)
    cli.add_argument("--until", type=int, required=True)
    run(**vars(cli.parse_args()))
