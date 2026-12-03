"""Common-checkpoint transfer, public retention and controlled delivery interventions."""

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from loopqwen.calculator_tool import calculate
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.v3 import features
from scripts.middle_depth_budget import worker
from scripts.middle_depth_manuals import material, evidence
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_conversion import exits, prepare
from scripts.procedure_fit import RELEASE
from scripts.procedure_mixture import policy_case
from scripts.procedure_transfer import sql_world
from scripts.routing_successor import new_cache, hidden, install
from scripts.loopqwen_n1_train import logits_of

MODELS = (
    "rules-k1",
    "rules-w2",
    "rules-k1-seed71093",
    "rules-w2-seed71093",
    "rules-time",
    "bank-dense-answer",
    "bank-dense-paired",
    "bank-dense-operands-paired",
    "base",
    "conversion-mix",
    "conversion-half",
    "conversion-ordinary",
    "recurrent-192",
    "twin-192",
    "time-twin",
    "instruct-4bit",
    "strong-4bit",
)


class Reader:
    def __init__(self, arm):
        self.arm = arm
        self.k = (
            2 if arm in ("conversion-half", "conversion-mix", "recurrent-192") else 1
        )
        if arm in ("instruct-4bit", "strong-4bit"):
            source = (
                Path.home()
                / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
                if arm == "instruct-4bit"
                else Path("data/research_external/cross-view-teacher")
            )
            model, self.tok = load(str(source))
            self.text = getattr(model, "language_model", model)
            if arm == "instruct-4bit":
                nn.quantize(self.text, group_size=64, bits=4)
            (shard,) = sorted(source.glob("*.safetensors"))
            weights_sha = digest(shard)
            if (
                arm == "strong-4bit"
                and weights_sha
                != "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db"
            ):
                raise ValueError("strong comparator differs from the pinned download")
            self.identity = f"{source.name}/{weights_sha}/int4-group64"
        else:
            f = features.Frozen()
            self.text, self.tok = f.text, f.tokenizer
            self.identity = f.revision
            if arm != "base":
                prepare(self.text, arm.removeprefix("conversion-")) if arm.startswith(
                    "conversion-"
                ) else install(self.text)
                delta = RELEASE / (arm + ".safetensors")
                self.identity = digest(delta)
                if self.identity != read(delta.with_suffix(".json"))["sha256"]:
                    raise ValueError(delta)
                self.text.load_weights(str(delta), strict=False)
        self.text.eval()

    def cache(self):
        if self.arm in ("instruct-4bit", "strong-4bit"):
            return make_prompt_cache(self.text)
        return new_cache(self.text, self.k)

    def logits(self, ids, cache):
        inp = mx.array([ids])
        if self.arm in ("instruct-4bit", "strong-4bit"):
            return self.text(inp, cache=cache)
        h = (
            exits(self.text, inp, cache)
            if self.arm == "conversion-mix"
            else hidden(self.text, inp, self.k, cache)
        )
        return logits_of(self.text, h)

    def decode(self, prompt, style, cap, guard):
        if style == "thinking":
            text, stops = render(self.tok, prompt, True)
        elif style == "instruct":
            text = self.tok.apply_chat_template(
                [dict(role="user", content=prompt)],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            stops = self.tok.encode("<|im_end|>", add_special_tokens=False)
        else:
            text, stops = prompt, []
        ids = self.tok.encode(text, add_special_tokens=False)
        c = self.cache()
        mx.synchronize()
        start = time.monotonic()
        for i in range(0, len(ids), 128):
            lg = self.logits(ids[i : i + 128], c)[0, -1]
            mx.eval(lg)
        out = []
        stop = "length"
        for j in range(cap):
            t = int(mx.argmax(lg))
            out.append(t)
            if t in [self.tok.eos_token_id, *stops]:
                stop = "boundary"
                break
            if style == "completion" and "\n" in self.tok.decode(out):
                stop = "newline"
                break
            if j + 1 < cap:
                lg = self.logits([t], c)[0, -1]
            guard()
        raw = self.tok.decode(out[:-1] if stop == "boundary" else out)
        delivered = (
            (raw.split("</think>", 1)[1] if "</think>" in raw else "")
            if style == "thinking"
            else raw
        )
        return dict(
            prompt_ids=ids,
            ids=out,
            text=raw,
            delivered=delivered.strip(),
            stop=stop,
            seconds=time.monotonic() - start,
        )


def build():
    rows = []

    def add(family, world, edition, query, prompt, gold, style="completion", cap=12):
        rows.append(
            dict(
                family=family,
                world=world,
                edition=edition,
                query=query,
                prompt=prompt,
                gold=str(gold),
                style=style,
                cap=cap,
            )
        )

    for i in range(12):
        for e, p in enumerate(policy_case("transfer", i)):
            for q, a in enumerate(p["answers"]):
                add(
                    "policy",
                    i,
                    e,
                    q,
                    p["document"] + "\n" + a["question"] + ". Decision?\nAnswer:",
                    a["action"],
                )
    for i in range(12):
        for j, x in enumerate(sql_world(2500 + i)["rows"]):
            statements = x["commands"]
            # Each fork receives the same transaction evidence and only its own read-only query.
            sql = [s for s in statements if not s.startswith("SELECT")] + [
                statements[-1]
            ]
            add(
                "sqlite",
                i,
                j // 2,
                j % 2,
                "\n".join(sql) + "\nResult of the last query:",
                x["actual"],
            )
    for i, w in enumerate(read(ROOT / "development.json")[:32]):
        for e, doc in enumerate(w["documents"]):
            for q, query in enumerate(w["questions"]):
                add("dials", i, e, q, doc + query, w["answers"][e][q])
    for i in range(12):
        rng = random.Random(f"new-publication-62721-{i}")
        team = rng.sample(["Cedar", "Oak", "Ash", "Maple", "Elm", "Ilex"], 2)
        ids = rng.sample(range(101, 999), 3)
        for e in (0, 1):
            for q in (0, 1):
                vals = [ids[2] if e else ids[0], ids[1]]
                facts = [
                    f"The {n} workshop has dossier {v}." for n, v in zip(team, vals)
                ]
                add(
                    "new-facts",
                    i,
                    e,
                    q,
                    "Bulletin. "
                    + " ".join(facts[:: 1 if i % 2 else -1])
                    + f"\nWhat dossier number belongs to {team[q]}?\nAnswer:",
                    vals[q],
                )
    for i, line in enumerate(
        Path("data/research_external/gsm-test-official.jsonl")
        .read_text()
        .splitlines()[:8]
    ):
        p = json.loads(line)
        add(
            "gsm8k-thinking",
            i,
            0,
            0,
            p["question"] + " End with only the numerical answer on its own line.",
            p["answer"].split("####")[-1].strip(),
            "thinking",
            256,
        )
    save(ROOT / "transfer-panel.json", rows)


def transfer(reader, guard):
    rows = read(ROOT / "transfer-panel.json")
    for family in sorted({r["family"] for r in rows}):
        path = OUT / "transfer" / reader.arm / (family + ".json")
        if path.exists():
            continue
        records = []
        cohort = [r for r in rows if r["family"] == family]
        # The expensive practical comparison uses four prospectively ordered worlds/family.
        if reader.arm in ("instruct-4bit", "strong-4bit"):
            cohort = [r for r in cohort if r["world"] < 4]
        for row in cohort:
            style = row["style"]
            if reader.arm in ("instruct-4bit", "strong-4bit") and style == "completion":
                style = "instruct"
            pred = reader.decode(
                row["prompt"], style, row["cap"] if style != "instruct" else 48, guard
            )
            pick = pred["delivered"].lower().strip().rstrip(".")
            if family == "gsm8k-thinking":
                lines = pick.splitlines()
                pick = lines[-1].strip().replace(",", "") if lines else None
            records.append(
                dict(
                    family=family,
                    world=row["world"],
                    edition=row["edition"],
                    query=row["query"],
                    gold=row["gold"],
                    correct=pick == row["gold"].lower().replace(",", ""),
                    template=style,
                    **pred,
                )
            )
        save(path, dict(identity=reader.identity, rows=records))


def retention(reader, guard):
    paths = Path("docs/measurements/middle-depth/standard-five")
    gold = {r["key"]: r["gold"] for r in read(paths / "base-grades.json")}
    rs = []
    counts = Counter()
    for row in read(Path("data/standard-five/requests.json")):
        key = row["key"]
        family = key.split("/")[0]
        if (
            family not in ("arc_challenge", "winogrande", "sciq")
            or counts[family] >= 16
        ):
            continue
        counts[family] += 1
        scores = []
        mx.synchronize()
        start = time.monotonic()
        for ctx, choice in row["requests"]:
            p = reader.tok.encode(ctx.rstrip(), add_special_tokens=False)
            seq = reader.tok.encode(ctx + choice, add_special_tokens=False)
            if seq[: len(p)] != p:
                raise ValueError(key)
            a = seq[len(p) :]
            lg = reader.logits(seq[:-1], reader.cache())[0, len(p) - 1 :].astype(
                mx.float32
            )
            ll = float(
                mx.take_along_axis(
                    nn.log_softmax(lg), mx.array(a)[:, None], axis=1
                ).sum()
            )
            scores.append(ll if family == "winogrande" else ll / len(choice.strip()))
        pick = max(range(len(scores)), key=scores.__getitem__)
        rs.append(
            dict(
                key=key,
                gold=gold[key],
                pick=pick,
                scores=scores,
                correct=pick == gold[key],
                seconds=time.monotonic() - start,
            )
        )
        guard()
    save(
        OUT / "retention" / (reader.arm + ".json"),
        dict(identity=reader.identity, rows=rs),
    )


def manuals(reader, guard):
    rs = []
    for name in ("make", "tar"):
        spec, source, _ = material(name)
        for e in ("original", "edited", "irrelevant"):
            doc = source
            for before, after in spec.get(e, []):
                assert doc.count(before) == 1
                doc = doc.replace(before, after)
            gold = evidence(name, doc)
            assert gold == spec["answers"]["edited" if e == "edited" else "original"]
            if name == "make":
                patterns = [
                    r"(?m)^     objects = .+?\\\n +[^\n]+",
                    r"jobserver unavailable: using -j\d\.",
                ]
                x, y = gold["objects"], gold["jobs"]
                expr = f"{x}/{y}+1"
                question = "How many total time slots? Give the number alone."
                target = gold["total_slots"]
            else:
                patterns = [
                    r"(?m)^ +-rw-r--r-- gray/staff +\d+ [^\n]* blues$",
                    r"genfile --length \d+ > outfile",
                ]
                x, y = gold["blues_bytes"], gold["outfile_bytes"]
                expr = f"{max(x, y)}-{min(x, y)}"
                question = "How many bytes is the difference? Give the number alone."
                target = gold["difference_bytes"]
            passages = "\n".join(re.search(pat, doc).group() for pat in patterns)
            result = calculate([expr])["value"]
            assert result == str(target)
            for stage, context in [
                ("passage", passages),
                ("operands", passages + f"\nVerified operands: {x}, {y}."),
                ("return", passages + f"\nCalculator({expr}) returned {result}."),
                (
                    "wrong-return",
                    passages + f"\nCalculator({expr}) returned {target + 1}.",
                ),
            ]:
                prompt = spec["question"] + "\n" + context + "\n" + question
                pred = reader.decode(prompt, "thinking", 192, guard)
                rs.append(
                    dict(
                        source=name,
                        edition=e,
                        stage=stage,
                        prompt=prompt,
                        gold=target,
                        correct=bool(
                            re.fullmatch(
                                str(target) + r"\.?", pred["delivered"].strip()
                            )
                        ),
                        **pred,
                    )
                )
    save(
        OUT / "manual-intervention" / (reader.arm + ".json"),
        dict(identity=reader.identity, rows=rs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "transfer", "retention", "manuals"))
    p.add_argument("--arm", choices=MODELS, default="base")
    a = p.parse_args()
    if a.action == "build":
        build()
    else:
        with worker(
            "procedure", a.action + "-" + a.arm, root=OUT, budgets=BUDGET
        ) as guard:
            globals()[a.action](Reader(a.arm), guard)
