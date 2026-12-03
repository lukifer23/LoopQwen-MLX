"""Price correct free delivery under both evidence contexts of a published source pair."""

import argparse
import gzip
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.identity import fingerprint
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from loopqwen.research.contrastive_grading import attested, selected_choice
from loopqwen.research.native_function_data import token_pair
from loopqwen.research.table_worlds import present
from scripts.contrastive_world_material import reasoning_rows, service_rows, table_rows
from scripts.generalist_calculator_results import paired
from scripts.generalist_delivery_data import SOURCE
from scripts.generalist_material import DATA, OUT, ROOT

SPLIT = "delivery-pairs"
DESIGN = ROOT / (SPLIT + ".md")
PIN = ROOT / (SPLIT + ".json")
PUBLIC = DATA / (SPLIT + ".json")
KEYS = DATA / "delivery-pair-keys.json"
FOLDER = OUT / "grounded-delivery"
ACTORS = (
    "base",
    "preference-12031-2048-q8",
    "delivery-positive-12031-2048-q8",
    "delivery-contrast-12031-2048-q8",
)


def matches(text, key):
    if key["family"] == "full_rows":
        return present(text, key["answer"])
    if key["family"] == "qualitative":
        return selected_choice(text, key["choices"]) == key["answer"]
    if text.lstrip().startswith(("{", "[", "```")) or any(
        t in text for t in ("<tool_call>", "<tool_response>")
    ):
        return False
    return attested(text, key["supports"], key["returned"])


def grouped(keys, responses):
    if keys.keys() != responses.keys():
        raise ValueError("Missing or unexpected query")
    per = {}
    complete = {}
    for k, key in keys.items():
        reply = responses[k]
        other = keys[key["other"]]
        own = matches(reply["text"], key)
        donor = matches(reply["text"], other)
        ok = bool(not reply["capped"] and own and not donor)
        per[k] = {
            "group": key["group"],
            "correct": ok,
            "own": own,
            "donor": donor,
            **reply,
        }
        group = key["group"]
        complete[group] = complete.get(group, True) and ok
    return {
        "complete": complete,
        "rows": per,
        "by_family": {
            f: sum(ok for k, ok in complete.items() if k.startswith(f + "/"))
            for f in ("full_rows", "qualitative", "service_reply")
        },
    }


def enroll():
    path = SOURCE / "withheld.json.gz"
    if digest(path) != read(SOURCE / "qualification.json")["withheld"]:
        raise ValueError("Wrong held sources")
    with gzip.open(path, "rt") as f:
        held = json.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        turns = [
            r
            for r in table_rows(held["tables"], Path(tmp))
            if r["group"] == "full_rows"
        ]
    turns.extend(reasoning_rows(held["qualitative"]))
    services = {r["id"]: r for pair in held["services"] for r in pair}
    pairs = [{"ids": [r["id"] for r in p]} for p in held["services"]]
    turns.extend(
        r for r in service_rows(services, pairs) if r["group"] == "service_reply"
    )
    service_keys = {
        fingerprint(p["ids"]): [services[k] for k in p["ids"]] for p in pairs
    }
    units = defaultdict(list)
    for r in turns:
        units[r["group"], r["pair"]].append(r)
    tok = load(local_snapshot())
    keys = {}
    public = []
    exclusions = {}
    examples = defaultdict(dict)
    observed = {u[1] for u in units if u[0] == "full_rows"}
    for t in held["tables"]:
        if t["id"] not in observed:
            exclusions["full_rows/" + t["id"]] = (
                "full read unavailable for at least one edition"
            )
    for (family, source), members in sorted(units.items()):
        members.sort(key=lambda r: r["member"])
        if [r["member"] for r in members] != [0, 1]:
            raise ValueError("Incomplete source pair")
        group = family + "/" + source
        member_keys = []
        requests = []
        for i, r in enumerate(members):
            p, _ = token_pair(tok, r)
            prompt = tok.decode(p)
            key = {
                "family": family,
                "group": group,
                "answer": r["target"]["content"],
                "other": members[1 - i]["id"],
            }
            if family == "qualitative":
                key["choices"] = [m["target"]["content"] for m in members]
            if family == "service_reply":
                s = service_keys[source][i]
                key["returned"] = [list(v.values()) for v in s["observation"]]
                key["supports"] = [list(v["fields"].values()) for v in s["supports"]]
            member_keys.append(key)
            requests.append(
                {
                    "id": r["id"],
                    "family": family,
                    "group": group,
                    "prompt": prompt,
                    "prompt_ids": p,
                    "cap": 192,
                }
            )
        if max(len(req["prompt_ids"]) for req in requests) > 1536:
            exclusions[group] = "prefix exceeds 1536"
            continue
        if any(
            not matches(k["answer"], k) or matches(k["answer"], member_keys[1 - i])
            for i, k in enumerate(member_keys)
        ):
            exclusions[group] = "published reply does not uniquely satisfy scoring rule"
            continue
        public.extend(requests)
        for i, r in enumerate(members):
            key = member_keys[i]
            k = r["id"]
            keys[k] = key
            last_user = next(
                m["content"] for m in reversed(r["messages"]) if m["role"] == "user"
            )
            last = r["messages"][-1]
            raw = last["content"] if last["role"] == "tool" else ""
            data = json.loads(raw) if raw else []
            values = (
                list(data[0].values())
                if family == "service_reply"
                else data["rows"][0]
                if family == "full_rows" and data["rows"]
                else []
            )
            replies = {
                "own human reply": key["answer"],
                "same first human reply": member_keys[0]["answer"],
                "last user message": last_user,
                "raw tool result": raw,
                "first row values": "The first result lists "
                + ", ".join(str(v) for v in values)
                + "."
                if values
                else "",
            }
            for method, text in replies.items():
                examples[method][k] = {"text": text, "capped": False}
    if len(exclusions) + len(keys) // 2 != sum(len(v) for v in held.values()):
        raise ValueError("Unaccounted source groups")
    # Rotate families across batches. Both members of a unit are always retained.
    public.sort(key=lambda r: fingerprint([81837, r["id"]]))
    save(KEYS, keys)
    save(PUBLIC, public)
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "source": digest(path),
            "sha256": digest(PUBLIC),
            "keys": digest(KEYS),
            "rows": len(public),
            "pairs": {
                f: sum(k["family"] == f for k in keys.values()) // 2
                for f in ("full_rows", "qualitative", "service_reply")
            },
            "prompt_tokens": sum(len(r["prompt_ids"]) for r in public),
            "exclusions": exclusions,
        },
    )
    save(
        FOLDER / "pair-shortcuts.json",
        {name: grouped(keys, rs) for name, rs in examples.items()},
    )
    print(
        read(PIN)["pairs"],
        {
            name: sum(grouped(keys, rs)["complete"].values())
            for name, rs in examples.items()
        },
    )


def score(arm):
    pin = read(PIN)
    if (
        digest(KEYS) != pin["keys"]
        or digest(PUBLIC) != pin["sha256"]
        or digest(DESIGN) != pin["design"]
    ):
        raise ValueError("Enrollment changed")
    root = OUT / "generation" / SPLIT / "thinking/batch-8" / arm
    reqs = read(PUBLIC)
    results = {}
    seconds = 0.0
    inputs = {}
    for start in range(0, len(reqs), 8):
        p = root / f"{start:04}.json"
        r = read(p)
        if r["identity"]["cohort"] != pin["sha256"] or [x["id"] for x in r["rows"]] != [
            x["id"] for x in reqs[start : start + 8]
        ]:
            raise ValueError(p)
        seconds += r["batch_seconds"]
        inputs[p.name] = digest(p)
        results.update(
            {
                x["id"]: {
                    "text": x["visible"],
                    "capped": x["capped"],
                    "closed_thought": x["closed_thought"],
                }
                for x in r["rows"]
            }
        )
    rec = grouped(read(KEYS), results)
    save(
        FOLDER / "pairs" / (arm + ".json"),
        {**rec, "seconds": seconds, "inputs": inputs, "enrollment": digest(PIN)},
    )
    return rec


def compare():
    outputs = {arm: score(arm) for arm in ACTORS}
    candidate = outputs[ACTORS[-1]]["complete"]
    save(
        FOLDER / "pair-effects.json",
        {
            arm: paired(candidate, r["complete"])
            for arm, r in outputs.items()
            if arm != ACTORS[-1]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("enroll", "score", "compare"))
    p.add_argument("--arm", choices=ACTORS)
    a = p.parse_args()
    if a.action == "enroll":
        enroll()
    elif a.action == "compare":
        compare()
    elif a.arm:
        score(a.arm)
    else:
        p.error("score requires --arm")
