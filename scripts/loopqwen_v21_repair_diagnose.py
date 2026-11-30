"""Diagnose the measured step-491 checkpoint on fresh repair panels.

Three questions, on the parent weights only:

1. Does the current code reproduce the archived gate? Twenty-four archived holdout
   cases are regenerated at K1 and K3 and must match token for token.
2. Where does the ledger fail? Complete answers and per-field accuracy on the fresh
   development panel, split into quantity, unit price, line value and total where
   the answer makes them observable.
3. Does a stronger carried-state transplant move the answer? Three donation modes
   (last token, aligned tail span, whole carried tensor) against four controls
   (unpatched, same state, matched noise, pre-recurrent donor), scored by the greedy
   continuation. Gold continuation tokens never enter the prompt.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import mlx.core as mx

from loopqwen.io import digest, read, save
from loopqwen.ordinary_model import ordinary
from loopqwen.store import Store, load_config
from loopqwen.v21 import install
from loopqwen.v21_eval import answer_logprob, parse
from loopqwen.v21_grading import grade
from loopqwen.worlds import reference
from loopqwen.worlds.render import render
from scripts.loopqwen_v21_common import MODELS, REPORT, SEED, charged
from scripts.loopqwen_v21_worlds import save_gz

DATA = Path("research/sources/loopqwen-v21/repair")
WORLDS = Path("research/sources/loopqwen-v21/worlds")
OUT = REPORT / "repair"
PARENT = "921e4d491c1f6f0d12e2100ee46f25fc38370e922364317cef7051a743750176"
PROBE_TOKENS = 128
CONTINUATION_TOKENS = 5


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_model(generation, *, readout=True):
    base, tok, _ = ordinary(MODELS / "base", require_release=True)
    model = install(base.text, passes=1, seed=SEED, readout=readout)
    config = load_config()
    store = Store(config["root"], config)
    work = Path("outputs") / ("repair-diagnose-" + str(int(time.time())))
    destination = work / ("pinned-" + generation[:16])
    store.materialize(generation, destination)
    state = json.loads((destination / "state.json").read_text())
    for name, sha in state["hashes"].items():
        if digest(destination / name) != sha:
            raise ValueError("damaged generation")
    from mlx.utils import tree_flatten

    weights = mx.load(str(destination / "adapters.safetensors"))
    expected = dict(tree_flatten(model.trainable_parameters()))
    if set(weights) != set(expected):
        raise ValueError("tensor inventory differs")
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    store.close()
    return model, tok, destination, state


def generate_plain(model, prompt_ids, max_tokens=PROBE_TOKENS):
    """Greedy decoding through the cached serving path, unchanged passes."""
    cache = model.make_cache()
    logits = model(mx.array([prompt_ids]), cache=cache)
    mx.eval(logits)
    produced = []
    for _ in range(max_tokens):
        token = int(mx.argmax(logits[0, -1]))
        if token in (248044, 248046):
            break
        produced.append(token)
        logits = model(mx.array([[token]]), cache=cache)
        mx.eval(logits)
    return produced


def generate_patched(model, prompt_ids, patch, max_tokens=CONTINUATION_TOKENS):
    """Uncached greedy continuation with a patch hook on the carried state."""
    produced = []
    ids = list(prompt_ids)
    for _ in range(max_tokens):
        _anchor, states = model.pass_states(mx.array([ids]), 2, patch=patch)
        hidden = model.coda(states[-1])[:, -1:]
        token = int(mx.argmax(model.project(hidden)[0, -1]))
        if token in (248044, 248046):
            break
        produced.append(token)
        ids.append(token)
    return produced


def probe(model, tok, rows, passes, *, free=False):
    model.span = replace(model.span, passes=passes)
    results = []
    for row in rows:
        ids = generate_plain(model, row["free_ids" if free else "prompt_ids"])
        text = tok.decode(ids)
        graded = grade(
            row["family"], row["expected"], text, row["instance"], row.get("missing", False)
        )
        endpoint = reference.execute(row["instance"])
        results.append(
            {
                "case_id": row["case_id"],
                "family": row["family"],
                "lineage": row["lineage"],
                "transitions": row["transitions"],
                "style": row["style"],
                "missing": row.get("missing", False),
                "expected": row["expected"],
                "text": text,
                "tokens": len(ids),
                "endpoint": endpoint.get("endpoint"),
                "query": row["instance"].get("query"),
                **{key: graded[key] for key in ("correct", "complete", "class", "fields")},
            }
        )
    return results


def parity(model, tok, archived, index, depth):
    """Regenerate archived cases and require identical token ids."""
    rows = [index[row["case_id"]] for row in archived]
    model.span = replace(model.span, passes=depth)
    checked = 0
    mismatches = []
    for row, expected in zip(rows, archived, strict=True):
        ids = generate_plain(model, row["prompt_ids"])
        checked += 1
        if list(ids) != list(expected["token_ids"]):
            mismatches.append(
                {
                    "case_id": row["case_id"],
                    "expected": expected["token_ids"],
                    "actual": list(ids),
                }
            )
    return {"depth": depth, "cases": checked, "mismatches": mismatches}


def ledger_fields(rows):
    """Per-field accuracy, counting a field only when the answer states it."""
    observable = Counter()
    correct = Counter()
    for row in rows:
        endpoint = row["endpoint"]
        if not endpoint or "stock" not in endpoint:
            continue
        gold = {
            "quantity": endpoint["stock"],
            "unit_price": endpoint["price"],
            "line_value": [endpoint["stock"][i] * endpoint["price"][i] for i in range(3)],
            "total": [endpoint["total"]],
        }
        numbers = {int(value) for value in re.findall(r"-?\d+", row["text"])}
        for field, values in gold.items():
            if all(value in numbers for value in values):
                correct[field] += 1
                observable[field] += 1
    return {
        "cases": len(rows),
        "all_values_stated_correct": dict(correct),
        "note": "a field counts only when every gold value for it appears in the answer",
    }


def summarise(rows):
    def block(subset):
        return {
            "correct": sum(row["correct"] for row in subset),
            "complete": sum(row["complete"] for row in subset),
            "total": len(subset),
        }

    families = {
        family: block([row for row in rows if row["family"] == family])
        for family in ("routing", "ledger", "power")
    }
    power = [row for row in rows if row["family"] == "power" and not row["missing"]]
    ledger = [row for row in rows if row["family"] == "ledger" and not row["missing"]]
    return {
        "pooled": block(rows),
        "families": families,
        "classes": dict(Counter(row["class"] for row in rows)),
        "power_feasible": block(
            [row for row in power if not row["expected"].upper().startswith("INFEASIBLE")]
        ),
        "power_infeasible": block(
            [row for row in power if row["expected"].upper().startswith("INFEASIBLE")]
        ),
        "power_wrong_infeasibility": sum(
            1 for row in power if row["fields"].get("negative") and row["expected"].upper().startswith("FEASIBLE")
        ),
        "ledger_stock": sum(
            1
            for row in ledger
            if row["endpoint"]
            and row["query"] is not None
            and row["fields"].get("stock") == row["endpoint"]["stock"][row["query"]]
        )
        if ledger
        else 0,
        "ledger_total": sum(
            1
            for row in ledger
            if row["endpoint"] and row["fields"].get("total") == row["endpoint"]["total"]
        ),
        "ledger": ledger_fields(ledger),
        "ledger_total_error": Counter(
            (row["fields"].get("total") or 0) - row["endpoint"]["total"]
            for row in ledger
            if row["endpoint"] and row["fields"].get("total") is not None
        ).most_common(6),
    }


# --------------------------------------------------------------- intervention
def span_plan(recipient_ids, donor_ids):
    """Longest token-identical suffix, which is where the question is restated."""
    size = 0
    while size < min(len(recipient_ids), len(donor_ids)):
        if recipient_ids[-1 - size] != donor_ids[-1 - size]:
            break
        size += 1
    return size


def _active(physical, mode):
    return physical == (-1 if mode == "pre" else 0)


def patch_span(vector, recipient_start, donor_start, width, mode):
    """Replace a token-aligned span of the carried state with the donor's span."""

    def patch(h, physical):
        if not _active(physical, mode) or width <= 0:
            return h
        if recipient_start + width > h.shape[1] or donor_start + width > vector.shape[1]:
            return h
        return mx.concatenate(
            [
                h[:, :recipient_start],
                vector[:, donor_start : donor_start + width],
                h[:, recipient_start + width :],
            ],
            axis=1,
        )

    return patch


def patch_all(vector, mode):
    """Replace the entire carried tensor. Only valid when the lengths agree."""

    def patch(h, physical):
        if not _active(physical, mode):
            return h
        if h.shape[1] != vector.shape[1]:
            return h
        return vector.astype(h.dtype)

    return patch


def common_mask(recipient_ids, donor_ids, width):
    """Positions where the two prompts carry the identical token."""
    size = min(len(recipient_ids), len(donor_ids))
    return [recipient_ids[i] == donor_ids[i] for i in range(size)]


def patch_mask(mask, vector, mode):
    """Replace only the token-aligned positions, keeping the differing ones."""

    def patch(h, physical):
        if not _active(physical, mode):
            return h
        width = h.shape[1]
        keep = list(mask[:width]) + [False] * max(0, width - len(mask))
        source = vector[:, :width]
        if source.shape[1] < width:
            pad = mx.repeat(source[:, -1:], width - source.shape[1], axis=1)
            source = mx.concatenate([source, pad], axis=1)
        return mx.where(mx.array(keep)[None, :, None], source, h).astype(h.dtype)

    return patch


def intervention_prompt(tok, instance):
    endpoint = reference.execute(instance)
    case = {
        "instance": instance,
        "family": "routing",
        "transitions": len(instance["moves"]),
        "endpoint": endpoint["endpoint"],
    }
    return tok.apply_chat_template(
        [{"role": "user", "content": render(case, "table", probe=True)["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def chat(tok, text):
    return tok.encode(text, add_special_tokens=False)


def answer_ids(tok, label):
    return tok.encode("FINAL: " + label + "<|im_end|>", add_special_tokens=False)


def run_intervention(model, tok, pair, index):
    recipient = intervention_prompt(tok, pair["recipient"])
    donor = intervention_prompt(tok, pair["donor"])
    same = intervention_prompt(tok, pair["same_state"])
    recipient_ids = chat(tok, recipient)
    donor_ids = chat(tok, donor)
    same_ids = chat(tok, same)
    implied_label = pair["implied_endpoint"]["label"]
    recipient_label = pair["recipient_endpoint"]["label"]
    same_label = pair["same_endpoint"]["label"]
    donor_label = pair["donor_endpoint"]["label"]

    model.span = replace(model.span, passes=1)
    anchor_d, donor_states = model.pass_states(mx.array([donor_ids]), 1)
    _a, same_states = model.pass_states(mx.array([same_ids]), 1)
    donor_last = donor_states[0][:, len(donor_ids) - 1 : len(donor_ids)]
    same_last = same_states[0][:, len(same_ids) - 1 : len(same_ids)]

    suffix = span_plan(recipient_ids, donor_ids)
    same_suffix = span_plan(recipient_ids, same_ids)
    equal = len(recipient_ids) == len(donor_ids)
    norm = float(mx.linalg.norm(donor_states[0]))
    mx.random.seed(21027 + index)
    noise_full = mx.random.normal(donor_states[0].shape)
    noise_full = (noise_full / mx.linalg.norm(noise_full) * norm).astype(donor_states[0].dtype)
    mx.random.seed(41027 + index)
    noise_last = mx.random.normal(donor_last.shape)
    noise_last = (
        noise_last / mx.linalg.norm(noise_last) * float(mx.linalg.norm(donor_last))
    ).astype(donor_last.dtype)

    r_width = len(recipient_ids)
    d_width = len(donor_ids)
    s_width = len(same_ids)
    conditions = {"unpatched": None}
    donor_modes = {}
    if equal:
        donor_modes["full"] = patch_all(donor_states[0], "post")
    if suffix:
        donor_modes["tail_span"] = patch_span(
            donor_states[0], r_width - suffix, d_width - suffix, suffix, "post"
        )
    mask = common_mask(recipient_ids, donor_ids, r_width)
    if any(mask):
        donor_modes["common_span"] = patch_mask(mask, donor_states[0], "post")
    donor_modes["last_token"] = patch_span(donor_states[0], r_width - 1, d_width - 1, 1, "post")
    if equal:
        donor_modes["pre_recurrent"] = patch_all(anchor_d, "pre")
    else:
        donor_modes["pre_recurrent"] = patch_mask(
            common_mask(recipient_ids, donor_ids, r_width), anchor_d, "pre"
        )
    controls = {}
    if equal:
        controls["same_state_full"] = patch_all(same_states[0], "post")
        controls["noise_full"] = patch_all(noise_full, "post")
    if same_suffix:
        controls["same_state_tail_span"] = patch_span(
            same_states[0], r_width - same_suffix, s_width - same_suffix, same_suffix, "post"
        )
    if suffix:
        controls["noise_tail_span"] = patch_span(
            noise_full, r_width - suffix, d_width - suffix, suffix, "post"
        )
    if any(mask):
        controls["same_state_common_span"] = patch_mask(
            common_mask(recipient_ids, same_ids, r_width), same_states[0], "post"
        )
        controls["noise_common_span"] = patch_mask(mask, noise_full, "post")
    controls["same_state_last_token"] = patch_span(
        same_states[0], r_width - 1, s_width - 1, 1, "post"
    )
    controls["noise_last_token"] = patch_span(noise_last, r_width - 1, d_width - 1, 1, "post")

    labels = {
        "implied": implied_label,
        "recipient": recipient_label,
        "donor": donor_label,
        "same": same_label,
    }
    scores = {}
    for name, patch in {**conditions, **donor_modes, **controls}.items():
        model.span = replace(model.span, passes=2)
        produced = generate_patched(model, recipient_ids, patch)
        text = tok.decode(produced)
        parsed = parse("routing", text, pair["recipient"])
        scores[name] = {
            "text": text,
            "parsed": parsed,
            "implied": parsed == implied_label,
            "recipient": parsed == recipient_label,
            "donor": parsed == donor_label,
            "same": parsed == same_label,
        }
    # Log-probability margin on the fixed answer strings, comparable with the
    # published last-token result.
    margins = {}
    for name in ("unpatched", "last_token", "tail_span", "common_span", "full",
                 "pre_recurrent", "same_state_common_span", "noise_common_span"):
        patch = {**conditions, **donor_modes, **controls}.get(name)
        if patch is None and name != "unpatched":
            continue
        implied = answer_logprob(model, recipient_ids, answer_ids(tok, implied_label), 2, patch=patch)
        own = answer_logprob(model, recipient_ids, answer_ids(tok, recipient_label), 2, patch=patch)
        margins[name] = {"implied": implied, "own": own, "margin": implied - own}
    return {
        "pair_id": pair["pair_id"],
        "labels": labels,
        "suffix_tokens": suffix,
        "same_suffix_tokens": same_suffix,
        "equal_length": equal,
        "recipient_tokens": len(recipient_ids),
        "donor_tokens": len(donor_ids),
        "scores": scores,
        "margins": margins,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", default=PARENT)
    parser.add_argument("--cap", type=float, default=1200.0, help="Wall-clock cap in seconds")
    parser.add_argument(
        "--interventions-only",
        action="store_true",
        help="Re-run only the state swap and merge it into the existing receipt",
    )
    args = parser.parse_args()
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    with charged("mechanism", "mechanism/diagnose-repair") as guard:
        model, tok, directory, state = load_model(args.generation)
        guard(force=True)

        prior = read(OUT / "diagnose.json") if args.interventions_only else None
        if prior is None:
            # 1. Code-change parity against the archived gate.
            archived = load_gz(REPORT / "mechanism" / "grades.json.gz")["holdout"]
            natural_index = {
                row["case_id"]: row for row in load_gz(WORLDS / "holdout.json.gz")
            }
            checks = []
            for depth in ("1", "3"):
                subset = list(archived[depth])[:24]
                checks.append(parity(model, tok, subset, natural_index, int(depth)))
            parity_ok = all(not item["mismatches"] for item in checks)

            # 2. Fresh development panel at K1 and K3.
            dev = load_gz(DATA / "repair-dev.json.gz")
            ledger_dev = [
                row for row in dev if row["family"] == "ledger" and row["style"] == "table"
            ]
            results = {}
            for passes in (1, 3):
                results[passes] = probe(model, tok, dev, passes)
                guard(force=True)
            free = {
                1: probe(model, tok, ledger_dev, 1, free=True),
                3: probe(model, tok, ledger_dev, 3, free=True),
            }
            guard(force=True)
        else:
            checks = prior["parity"]["checks"]
            parity_ok = prior["parity"]["ok"]
            results = None
            free = None

        # 3. Stronger state swap on the frozen pairs.
        pairs = load_gz(DATA / "repair-pairs.json.gz")
        rows = []
        for index, pair in enumerate(pairs):
            rows.append(run_intervention(model, tok, pair, index))
            guard(force=True)
            if time.monotonic() - started > args.cap:
                break

        if prior is None:
            summary = {passes: summarise(value) for passes, value in results.items()}
            free_summary = {passes: summarise(value) for passes, value in free.items()}
        else:
            summary = {int(key): value for key, value in prior["dev"].items()}
            free_summary = {
                int(key): value for key, value in prior["dev_free_ledger"].items()
            }

        names = sorted({name for row in rows for name in row["scores"]})
        labelled = {
            name: {
                "implied": sum(
                    int(row["scores"].get(name, {}).get("implied", False)) for row in rows
                ),
                "recipient": sum(
                    int(row["scores"].get(name, {}).get("recipient", False)) for row in rows
                ),
                "donor": sum(
                    int(row["scores"].get(name, {}).get("donor", False)) for row in rows
                ),
                "total": sum(1 for row in rows if name in row["scores"]),
            }
            for name in names
        }
        margins = {}
        for name in names:
            values = [
                row["margins"][name]["margin"]
                for row in rows
                if name in row["margins"]
            ]
            if values:
                margins[name] = {"mean": sum(values) / len(values), "n": len(values)}
        receipt = {
            "generation": args.generation,
            "step": state.get("step"),
            "positions": state.get("positions"),
            "directory": str(directory),
            "parity": {"ok": parity_ok, "checks": checks},
            "dev": summary,
            "dev_free_ledger": free_summary,
            "interventions": {
                "pairs": len(rows),
                "labels": labelled,
                "margins": margins,
                "suffix": Counter(row["suffix_tokens"] for row in rows).most_common(5),
                "equal_length": sum(row["equal_length"] for row in rows),
                "cases": rows,
            },
            "seconds": time.monotonic() - started,
            "peak_bytes": mx.get_peak_memory(),
            "decoding": {"max_tokens": PROBE_TOKENS, "greedy": True},
        }
        save(OUT / "diagnose.json", receipt)
        if prior is None:
            save_gz(OUT / "diagnose-cases.json.gz", {"dev": results, "free": free})
        print(
            json.dumps(
                {
                    "parity": parity_ok,
                    "dev": summary,
                    "free": free_summary,
                    "labels": labelled,
                    "margins": margins,
                    "seconds": receipt["seconds"],
                },
                indent=1,
            )[:6000]
        )


if __name__ == "__main__":
    main()
