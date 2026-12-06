"""Build training-only answer comparisons for a shared recurrent verifier readout."""

import argparse
import ast
import json
import random
import re
from array import array
from collections import Counter
from fractions import Fraction
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.answer_revision import comparison_prompt, proposed
from loopqwen.calculator_tool import execute
from loopqwen.generalist_calculator import decimal_answer
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.audit_gsm_equations import amount
from scripts.generalist_material import DATA, OUT, ROOT, fingerprint, lines
from scripts.generalist_mine import judgment
from scripts.generalist_service_scale_data import PIN as SCALE_PIN
from scripts.generalist_service_scale_data import TRAIN as SCALE_TRAIN
from scripts.generalist_strong_content import FOLDER as STRONG
from scripts.rule_dialogue_material import OUT_OF_SCOPE

DESIGN = ROOT / "service-verifier.md"
PIN = DESIGN.with_suffix(".json")
TRAIN = DATA / "service-verifier-pairs.json"
DEST = OUT / "service-verifier"


def protected_windows():
    matches = set()
    words = set()
    inputs = {}
    for split in (
        "development",
        "confirmation",
        "transfer",
        "field",
        "clearance-return",
    ):
        path = DATA / (split + ".json")
        inputs[str(path)] = digest(path)
        for r in read(path):
            words.add(fingerprint(r["prompt"]))
            packed = array("I", r["prompt_ids"]).tobytes()
            matches.update(packed[i : i + 128] for i in range(0, len(packed) - 127, 4))
    return words, matches, inputs


def action(steps):
    return json.dumps(
        {"name": "calculate", "arguments": {"steps": steps}}, separators=(",", ":")
    )


def checked_change(steps, key, tok):
    """Alter exactly one binary operation and verify both arithmetic evaluations."""
    originals = execute(steps)
    gold = originals[-1]
    number_length = len(tok.encode(decimal_answer(gold), add_special_tokens=False))
    proposal_length = len(tok.encode(action(steps), add_special_tokens=False))
    options = []
    for i, s in enumerate(steps):
        tree = ast.parse(s, mode="eval")
        for j, node in enumerate(ast.walk(tree)):
            if isinstance(node, ast.BinOp):
                options.extend(
                    (i, j, op)
                    for op in (ast.Add, ast.Sub, ast.Mult, ast.Div)
                    if type(node.op) != op
                )
    random.Random("verifier-program/" + key).shuffle(options)
    for i, j, op in options:
        tree = ast.parse(steps[i], mode="eval")
        list(ast.walk(tree))[j].op = op()
        alt = list(steps)
        alt[i] = ast.unparse(tree).replace(" ", "")
        try:
            v = execute(alt)
            replay = []
            for expr in alt:
                actual = re.sub(
                    r"\br([1-9]\d*)\b",
                    lambda m, values=replay: "(" + str(values[int(m[1]) - 1]) + ")",
                    expr,
                )
                replay.append(amount(actual))
        except (ValueError, ArithmeticError, SyntaxError):
            continue
        if v != replay:
            raise ValueError("Independent altered-program execution differs")
        wrong = v[-1]
        if (
            wrong != gold
            and (wrong > 0) == (gold > 0)
            and (wrong < 0) == (gold < 0)
            and (wrong.denominator == 1) == (gold.denominator == 1)
            and len(tok.encode(decimal_answer(wrong), add_special_tokens=False))
            == number_length
            and len(tok.encode(action(alt), add_special_tokens=False))
            == proposal_length
        ):
            return alt
    return None


def public_prompt(tok, tokens):
    text = tok.decode(tokens)
    before, marker, rest = text.partition("<|im_start|>user\n")
    if (
        not marker
        or before
        or not rest.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n")
    ):
        raise ValueError("Unexpected stored user prompt")
    return rest.removesuffix("<|im_end|>\n<|im_start|>assistant\n<think>\n")


def build():
    tok = load(local_snapshot())
    known, windows, inputs = protected_windows()
    if any(digest(Path(k)) != v for k, v in inputs.items()):
        raise ValueError("Changed protected source")
    preference = read(ROOT / "preference-data.json")["splits"]
    seed_file = DATA / "verified-seed-pairs.json"
    strong_file = STRONG / "disagreements.json"
    seed_public = DATA / "seed-proposals.json"
    sources = {
        SCALE_TRAIN: read(SCALE_PIN)["training"],
        seed_file: read(OUT / "seed-proposals.json")["data_sha256"],
        seed_public: read(ROOT / "seed-proposals.json")["sha256"],
        strong_file: read(STRONG / "result.json")["material"],
        **{
            DATA / ("preferences-" + s + ".jsonl"): preference[s]["sha256"]
            for s in ("train", "validation")
        },
    }
    for p, sha in sources.items():
        if digest(p) != sha:
            raise ValueError(p)
        inputs[str(p)] = sha
    seen = set()
    rows = []
    rejected = Counter()

    def add(
        label, group, q, chosen, rejected_answer, source, *, split=None, detail=None
    ):
        key = fingerprint(q)
        if key in known or key in seen:
            rejected[label + "/repeated-request"] += 1
            return False
        candidates = [proposed(v, False) for v in (chosen, rejected_answer)]
        if (
            not all(ready for _, ready in candidates)
            or candidates[0][0]["answer"].split() == candidates[1][0]["answer"].split()
        ):
            rejected[label + "/ineligible"] += 1
            return False
        for s in (q, chosen, rejected_answer):
            if OUT_OF_SCOPE.search(s):
                rejected[label + "/outside-workload"] += 1
                return False
            ids = tok.encode(s, add_special_tokens=False)
            packed = array("I", ids).tobytes()
            if any(
                packed[i : i + 128] in windows for i in range(0, len(packed) - 127, 4)
            ):
                rejected[label + "/protected-span"] += 1
                return False
        if split is None:
            split = (
                "validation"
                if int(fingerprint("verifier-group/" + group)[:16], 16) % 5 == 0
                else "train"
            )
        good, bad = [v for v, _ in candidates]
        seen.add(key)
        preferred_second = bool(int(fingerprint("verifier-order/" + key)[:8], 16) % 2)
        a, b = (bad, good) if preferred_second else (good, bad)
        lengths = [
            len(comparison_prompt(tok, q, a, b)),
            len(comparison_prompt(tok, q, b, a)),
        ]
        rows.append(
            {
                "id": key,
                "label": label,
                "group": group,
                "split": split,
                "source": source,
                "question": q,
                "A": a,
                "B": b,
                "prefer_B": preferred_second,
                "lengths": lengths,
                "detail": detail,
            }
        )
        return True

    for split in ("validation", "train"):
        counts = Counter()
        for r in sorted(
            lines(DATA / ("preferences-" + split + ".jsonl")),
            key=lambda v: fingerprint("verifier-tulu/" + v["id"]),
        ):
            k = r["source"], len(r["chosen"]) > len(r["rejected"])
            if split == "train" and counts[k] >= 128:
                continue

            def visible(ids):
                raw = tok.decode(ids)
                if not raw.startswith("</think>\n\n") or not raw.endswith("<|im_end|>"):
                    raise ValueError("Different published response protocol")
                return raw.removeprefix("</think>\n\n").removesuffix("<|im_end|>")

            if add(
                "publisher",
                r["hash"],
                public_prompt(tok, r["p"]),
                visible(r["chosen"]),
                visible(r["rejected"]),
                r["id"],
                split=split,
                detail=r["source"],
            ):
                counts[k] += 1
        if split == "train" and (len(counts) != 8 or set(counts.values()) != {128}):
            raise ValueError("Unable to balance the publisher comparisons")
    qs = {r["id"]: r for r in read(seed_public)}
    for r in read(seed_file):
        q = qs[r["id"]]
        good, bad = r["chosen_visible"], r["rejected_visible"]
        if (
            judgment(q["family"], good, q["gold"]),
            judgment(q["family"], bad, q["gold"]),
        ) != (True, False):
            raise ValueError(q["id"])
        add(
            "certified",
            str(r["group"]),
            q["prompt"],
            good,
            bad,
            r["id"],
            detail=r["chosen_from"],
        )
    for r in read(strong_file):
        winner = "teacher" if r["teacher_verdict"] is True else "student"
        loser = "student" if winner == "teacher" else "teacher"
        if (
            r[winner + "_capped"]
            or judgment(r["family"], r[winner], r["gold"]) is not True
        ):
            raise ValueError(r["id"])
        if (
            r[loser + "_capped"]
            or judgment(r["family"], r[loser], r["gold"]) is not False
        ):
            rejected["certified/uncertain-or-capped-alternative"] += 1
            continue
        add(
            "certified",
            str(r["group"]),
            r["prompt"],
            r[winner],
            r[loser],
            r["id"],
            detail=winner,
        )
    pilot = PIN.with_name("verifier-program-pilot.json")
    inputs[str(pilot)] = digest(pilot)
    used = set(read(pilot)["sources"])
    programs = 0
    for r in sorted(
        (v for v in read(SCALE_TRAIN) if v["family"] == "school-program"),
        key=lambda v: fingerprint("verifier-school/" + v["source"]),
    ):
        good = (
            tok.decode(r["a"])
            .partition("</think>")[2]
            .strip()
            .removesuffix("<|im_end|>")
        )
        if r["source"] in used:
            continue
        raw_steps = json.loads(good)["arguments"]["steps"]
        steps = [
            ast.unparse(ast.parse(s, mode="eval")).replace(" ", "") for s in raw_steps
        ]
        if execute(steps) != execute(raw_steps):
            raise ValueError("Program normalization changed the reference")
        good = action(steps)
        if execute(steps)[-1] != Fraction(r["provenance"]["answer"].replace(",", "")):
            raise ValueError(r["source"])
        alt = checked_change(steps, r["source"], tok)
        if alt is None:
            rejected["program/no-distinct-length-matched-rewrite"] += 1
            continue
        bad = json.dumps(
            {"name": "calculate", "arguments": {"steps": alt}}, separators=(",", ":")
        )
        if add(
            "program",
            r["source"],
            public_prompt(tok, r["compact"]),
            good,
            bad,
            r["source"],
            detail="one changed binary operator",
        ):
            programs += 1
        if programs == 384:
            break
    if programs != 384 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete verified corpus")
    train_groups = {r["group"] for r in rows if r["split"] == "train"}
    if train_groups & {r["group"] for r in rows if r["split"] == "validation"}:
        raise ValueError("Shared readout fitting and testing group")
    rows.sort(key=lambda r: r["id"])
    save(TRAIN, rows)
    counts = {}
    for split in ("train", "validation"):
        for label in ("publisher", "certified", "program"):
            pool = [r for r in rows if (r["split"], r["label"]) == (split, label)]
            longer = shorter = ties = 0
            for r in pool:
                a, b = [
                    len(tok.encode(r[k]["answer"], add_special_tokens=False))
                    for k in ("A", "B")
                ]
                ties += a == b
                longer += a != b and (b > a) == r["prefer_B"]
                shorter += a != b and (b < a) == r["prefer_B"]
            counts[split + "/" + label] = {
                "pairs": len(pool),
                "groups": len({r["group"] for r in pool}),
                "prefer_B": sum(r["prefer_B"] for r in pool),
                "comparison_tokens": sum(sum(r["lengths"]) for r in pool),
                "prefer_longer_wins": longer,
                "prefer_shorter_wins": shorter,
                "length_ties": ties,
                "details": dict(Counter(r["detail"] for r in pool)),
            }
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "code": digest(Path(__file__)),
            "pairs": digest(TRAIN),
            "inputs": inputs,
            "counts": counts,
            "rejections": dict(rejected),
            "scope": "Ordered alternatives, prompts and labels remain local under the original data terms. Rebuild from the pinned source files. No protected evaluation question or grader is supplied to the verifier. The public preference training pool and verified training examples have prior backbone exposure.",
        },
    )
    print({k: v["pairs"] for k, v in counts.items()}, dict(rejected), flush=True)


def opportunity():
    from scripts.generalist_service_retry import ARMS
    from scripts.generalist_service_retry import DEST as retry

    readers = [a for a in ARMS if a != "base"]
    opportunity = {}
    for a in readers:
        p = retry / (a + ".json")
        if not p.is_file():
            partial = retry / (a + "-partial.json")
            opportunity[a] = {
                "complete": False,
                "observed": read(partial)["observed"] if partial.is_file() else 0,
            }
            continue
        r = read(p)
        n = sum(not v["first"]["content"] and v["retry"]["content"] for v in r["rows"])
        if (
            sum(v["first"]["content"] for v in r["rows"]) + n
            != r["oracle_ceiling"]["content"]
        ):
            raise ValueError(a)
        opportunity[a] = {
            "complete": True,
            "potential_rescues": n,
            "oracle": r["oracle_ceiling"]["content"],
            "source": digest(p),
        }
    result = {
        "corpus": digest(PIN),
        "arms": opportunity,
        "eligible": all(
            v["complete"] and v["potential_rescues"] >= 12 for v in opportunity.values()
        ),
    }
    save(DEST / "opportunity.json", result)
    print(result, flush=True)
    return result


def rebuild():
    import subprocess

    from scripts.generalist_rehearsal_rebuild import scoring_tree

    pin = read(PIN)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    paths = [Path(k) for k in pin["inputs"]]
    sources = [p for p in paths if p.is_relative_to(DATA)]
    files = [
        Path("loopqwen"),
        Path("scripts"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        OUT / "seed-proposals.json",
        STRONG / "result.json",
        STRONG / "disagreements.json",
    ]
    with scoring_tree(commit, files, sources) as (checkout, run):
        run("verifier_pairs", "build")
        if (
            digest(checkout / PIN) != digest(PIN)
            or digest(checkout / TRAIN) != pin["pairs"]
        ):
            raise ValueError("Reconstructed checker corpus differs")
    save(
        DEST / "clean-inputs.json",
        {
            "commit": commit,
            "verified_pairs": pin["pairs"],
            "enrollment": digest(PIN),
            "rows": sum(v["pairs"] for v in pin["counts"].values()),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", "opportunity", "rebuild"))
    {"build": build, "opportunity": opportunity, "rebuild": rebuild}[
        cli.parse_args().phase
    ]()
