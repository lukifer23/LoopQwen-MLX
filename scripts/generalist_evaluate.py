"""Native batched generation with exact cohort pins and restartable per-batch receipts."""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import batch_generate

from loopqwen.generalist_release import load_for_service
from loopqwen.io import digest, read, save
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.middle_depth_budget import worker

SUPERVISED_REPLICA = ("generalist-supervised-replica", 180)
WEIGHT_AVERAGE = ("generalist-weight-average", 480)
PROCEDURE_TRANSFER = ("generalist-procedure-transfer", 700)
PROCEDURE_EXACT = ("generalist-procedure-exact", 450)


def serving_arm(name):
    bits = (
        None
        if name == "base" or name.endswith("-bf16")
        else 8
        if name.endswith("-q8")
        else 4
    )
    key = name.removesuffix("-bf16").removesuffix("-q8").removesuffix("-q4")
    return (None if key == "base" else RELEASE / (key + ".safetensors")), bits


def load_arm(name):
    if name.endswith("-diagonal"):
        from loopqwen.rank_modulation import ModulatedLinear
        from scripts.generalist_modulation_fit import DIAGONAL

        if name not in DIAGONAL:
            raise ValueError("Unknown diagonal intervention")
        model, tok, identity, bits, recurrent = load_arm(name.removesuffix("-diagonal"))
        for _, layer in model.text.named_modules():
            if isinstance(layer, ModulatedLinear):
                layer.diagonal_only = True
        return model, tok, identity + "/diagonal", bits, recurrent
    if name in {"instruct-q4", "strong-q4"}:
        from scripts.procedure_panel import Reader

        if name == "strong-q4":
            reader = Reader("strong-4bit")
            pin = read(Path("docs/measurements/procedure/strong-storage.json"))[
                "upstream"
            ]
        else:
            reader = Reader("instruct-4bit")
            pin = read(Path("research/experiments/projected-distillation-01.json"))[
                "teacher"
            ]
        if reader.identity.split("/")[-2] != pin["sha256"]:
            raise ValueError("Instruction comparator differs from the frozen tutor")
        mx.eval(reader.text.parameters())
        return reader.text, reader.tok, pin["sha256"], 4, False
    single_visit = name.endswith("-once")
    release, bits = serving_arm(name.removesuffix("-once"))
    if single_visit and release is None:
        raise ValueError("The single-visit diagnostic requires a trained release")
    model, tok = load_for_service(
        candidate=release is not None, weights=release, bits=bits
    )
    identity = (
        digest(release) if release else "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
    )
    if single_visit:
        return model.text, tok, identity + "/single-visit", bits, False
    return model, tok, identity, bits, release is not None


def run(arm, split, width=8, protocol="thinking"):
    direct = protocol == "native-direct"
    teaching = split == "strong-content-training"
    contract = split == "publisher-calculator-contract"
    practical = contract or split in {"publisher-service", "publisher-scalar-service"}
    crossed = False
    if practical:
        from scripts.generalist_publisher_service import PARENT, PRACTICAL, SCALAR, SCALAR_ARMS, SPLIT

        crossed = arm == PARENT and ((split == SPLIT and direct) or (split == SCALAR and protocol == "thinking"))
        allowed = SCALAR_ARMS if split == SCALAR else PRACTICAL
        if contract:
            from scripts import generalist_publisher_contract as contract_study

            allowed = contract_study.ARMS
        if width != 8 or (not crossed and (arm not in allowed or not direct)):
            raise ValueError("Unexpected practical reader or protocol")
    if teaching:
        from scripts import generalist_strong_content as proposals

        if arm not in proposals.ARMS or width != 8 or not direct:
            raise ValueError(
                "Training proposals require both enrolled direct-template readers at width eight"
            )
    if (
        direct
        and not teaching
        and not practical
        and (
            split != "development"
            or width != 8
            or arm
            not in {"base", "instruct-q4", "strong-q4", "preference-12031-2048-q8"}
        )
    ):
        raise ValueError(
            "Native direct-answer evaluation requires an enrolled development reader"
        )
    reserved = protocol == "thinking-reserve"
    if reserved and (
        split not in {"development", "finance-interventions", "service-forks"} or width != 8
    ):
        raise ValueError(
            "Answer reservation uses the enrolled development protocols at width eight"
        )
    queued = protocol == "thinking-queued"
    if queued and (split not in {"development", "seed-proposals"} or width != 8):
        raise ValueError(
            "Queued service requires an enrolled panel and eight decode slots"
        )
    if split in ("confirmation", "transfer", "field"):
        from scripts.generalist_qualification import require_pair

        require_pair(arm)
    pin = (
        read(ROOT / (split + ".json"))
        if split
        in {
            "field",
            "finance-interventions",
            "training-errors",
            "seed-proposals",
            "strong-content-training",
            "calculator-exhibits",
            "calculator-tatqa",
            "calendar-handoff",
            "clearance-return",
            "operand-visit",
            "delivery-pairs",
            "service-forks",
            "report-context",
            "publisher-service",
            "publisher-scalar-service",
            "publisher-calculator-contract",
        }
        else read(ROOT / "panels.json")["splits"][split]
    )
    path = DATA / (split + ".json")
    if digest(path) != pin["sha256"]:
        raise ValueError("cohort changed")
    rows = read(path)
    root = OUT / "generation" / split / protocol / f"batch-{width}" / arm
    ledger, limits = OUT, BUDGET
    group_budget = None
    additional_budget = None
    if arm == "base-q8" and (split, protocol) in {
        ("development", "thinking-long"), ("calculator-exhibits", "thinking"),
        ("calculator-tatqa", "thinking"),
    }:
        from scripts.generalist_service_precision import allowance

        ledger, limits, group_budget = allowance(split, protocol, width)
    elif teaching:
        if pin["design"] != digest(proposals.DESIGN):
            raise ValueError("Training proposal design changed")
        group_budget = proposals.BUDGET
    elif practical:
        from scripts.generalist_publisher_service import LIMIT, SCALAR_LIMIT

        if pin["design"] != digest(ROOT/(split+".md")):
            raise ValueError("Different practical publisher evaluation")
        group_budget = SCALAR_LIMIT if split == SCALAR else LIMIT
        if contract:
            group_budget = contract_study.LIMIT
        if crossed:
            from scripts import generalist_publisher_prompt_cross as crossing

            cross_pin = read(crossing.PIN)
            if cross_pin["design"] != digest(crossing.DESIGN) or cross_pin["arm"] != arm:
                raise ValueError("Different trained reader prompt crossing")
            group_budget = crossing.LIMIT
    elif split == "operand-visit":
        from scripts.generalist_operand_data import EVAL
        from scripts.generalist_operand_visit import READERS

        if arm not in READERS or width != 8 or protocol != "thinking-long" or pin["design"] != digest(ROOT / "operand-visit.md"):
            raise ValueError("Different frozen within-checkpoint visit diagnostic")
        group_budget, additional_budget = EVAL, ("operand-visit-eval", 90)
    elif split == "calendar-handoff":
        from scripts.generalist_calendar_handoff import DESIGN, READERS, WORLDS
        from scripts.generalist_operand_data import EVAL

        if (arm not in READERS or width != 8 or protocol != "thinking"
                or pin["design"] != digest(DESIGN) or pin["worlds"] != digest(WORLDS)):
            raise ValueError("Changed independent handoff transfer protocol")
        group_budget, additional_budget = EVAL, ("operand-calendar-transfer", 400)
    elif split == "clearance-return":
        from scripts.generalist_clearance_return import DESIGN, LIMIT, READERS
        from scripts.generalist_service_scale_fit import ARMS, EVAL, FOLDER

        if (arm not in READERS or width != 8 or protocol != "thinking" or
            pin["design"] != digest(DESIGN) or
            not all((FOLDER / (name + ".json")).is_file() for name in ARMS)):
            raise ValueError("Clearance returns require the registered readers and completed primary comparisons")
        group_budget, additional_budget = EVAL, LIMIT
    elif arm.startswith("modulation-"):
        from scripts.generalist_modulation_fit import evaluation

        ledger, limits, group_budget = evaluation(arm, split, protocol, width)
    elif arm.startswith("scale-"):
        from scripts.generalist_service_scale_fit import ARMS, DESIGN, EVAL, PIN

        if arm not in ARMS or width != 8 or read(PIN)["design"] != digest(DESIGN) or (split,protocol) not in {("development","thinking-long"), ("calculator-exhibits","thinking"), ("calculator-tatqa","thinking")}:
            raise ValueError("Different scale-study comparison")
        group_budget=EVAL
    elif arm.startswith("operand-"):
        from scripts.generalist_operand_data import ARMS, DESIGN, EVAL, PIN

        protocols = {"thinking", "thinking-long"} if split == "development" else {"thinking"}
        if (arm not in ARMS or width != 8 or protocol not in protocols
                or split not in {"development", "calculator-exhibits", "calculator-tatqa", "report-context"}
                or read(PIN)["design"] != digest(DESIGN)):
            raise ValueError("Changed operand alignment service protocol")
        group_budget = EVAL
    elif arm.startswith("preserved-"):
        from scripts.generalist_decision_teacher import ARMS, DESIGN, EVAL, PIN

        protocols = {"thinking", "thinking-long"} if split == "development" else {"thinking"}
        if (arm not in ARMS or width != 8 or protocol not in protocols
                or split not in {"development", "calculator-exhibits", "calculator-tatqa", "report-context"}
                or read(PIN)["design"] != digest(DESIGN)):
            raise ValueError("Different decision distillation service protocol")
        group_budget = EVAL
    elif arm.startswith("nonfiction-"):
        from scripts.generalist_technical_rehearsal import ARMS, DESIGN, LIMIT, PIN

        long_rehearsal = protocol == "thinking-long" and split == "development" and arm in (
            ARMS["mixed-48109"], ARMS["mixed-59117"]
        )
        if (arm not in ARMS.values() or width != 8 or (protocol != "thinking" and not long_rehearsal)
                or split not in {"development", "calculator-exhibits", "calculator-tatqa", "report-context"}
                or read(PIN)["design"] != digest(DESIGN)):
            raise ValueError("Different technical rehearsal service protocol")
        group_budget = LIMIT
        if long_rehearsal:
            enrollment = read(ROOT / "technical-allowance.json")
            if any(digest(Path(p)) != sha for p, sha in enrollment.items()):
                raise ValueError("Changed long-allowance enrollment")
            additional_budget = ("technical-ordinary-long", 300)
    elif arm == "prose-repair-48109-512-q8":
        from scripts.generalist_prose_repair import DESIGN, EVAL_LIMIT, PIN

        if (read(PIN)["design"] != digest(DESIGN) or width != 8 or protocol != "thinking"
                or split not in {"development", "calculator-exhibits", "calculator-tatqa", "report-context"}):
            raise ValueError("Different prose repair service protocol")
        group_budget = EVAL_LIMIT
    elif arm == "dose-table-37003-half-q8":
        from scripts.generalist_filing_dose import LIMIT, retained

        if (not retained(arm)["passed"] or width != 8 or protocol != "thinking"
                or split not in {"development", "calculator-exhibits", "calculator-tatqa", "report-context"}):
            raise ValueError("Midpoint retention prerequisite or service protocol differs")
        group_budget = LIMIT
    elif arm.startswith("filing-"):
        from scripts.generalist_filing_fit import ARMS, DESIGN, EVAL_LIMIT, PIN

        allowed = {"thinking", "thinking-long"} if split == "development" else {"thinking"}
        if (arm not in ARMS or split not in {"development", "calculator-exhibits", "calculator-tatqa", "report-context"}
                or protocol not in allowed or width != 8 or read(PIN)["design"] != digest(DESIGN)):
            raise ValueError("Different filing-context evaluation")
        group_budget = EVAL_LIMIT
        if protocol == "thinking-long":
            additional_budget = ("generalist-filing-ordinary-long", 250)
    elif split == "report-context":
        from scripts.generalist_report_context import ARMS, DESIGN, LIMIT

        if arm not in ARMS or width != 8 or protocol != "thinking" or pin["design"] != digest(DESIGN):
            raise ValueError("Different financial presentation comparison")
        group_budget = LIMIT
    elif split == "service-forks" and protocol in {"thinking-reserve", "thinking-long"}:
        from scripts.generalist_service_budget import DESIGN, ENROLL, PARENT, LIMIT

        enrolled = read(ENROLL)
        if (arm not in {"base", PARENT} or width != 8 or enrolled["design"] != digest(DESIGN)
            or enrolled["worlds"] != pin["worlds"] or enrolled["public"] != digest(path)):
            raise ValueError("Different service budget intervention")
        group_budget = LIMIT
    elif split in {"delivery-pairs", "service-forks"}:
        from scripts.generalist_delivery_fit import EVAL_LIMIT
        from scripts.generalist_delivery_pairs import ACTORS

        if (
            width != 8
            or protocol != "thinking"
            or arm not in ACTORS
            or pin["design"] != digest(ROOT / (split + ".md"))
        ):
            raise ValueError("Different source-discrimination enrollment")
        group_budget = EVAL_LIMIT
    elif arm.endswith("-once") and arm.startswith(("anchor-", "rehearsal-")):
        from scripts.generalist_rehearsal_visits import DESIGN, LIMIT, ONCE, PIN, SPLITS

        registered = read(PIN)
        if (arm not in ONCE or split not in SPLITS or width != 8 or protocol != "thinking"
                or registered["design"] != digest(DESIGN) or registered["cohorts"][split] != digest(path)):
            raise ValueError("Different physical visit intervention")
        group_budget = LIMIT
    elif arm.startswith("rehearsal-"):
        from scripts.generalist_rehearsal_repeat import ARM, DESIGN, EVAL_LIMIT, PIN

        if (arm != ARM or width != 8 or read(PIN)["design"] != digest(DESIGN)
                or split not in {"development", "calculator-exhibits", "calculator-tatqa"}
                or protocol not in ({"thinking", "thinking-long"} if split == "development" else {"thinking"})):
            raise ValueError("Different rehearsal repetition enrollment")
        group_budget = EVAL_LIMIT
    elif arm.startswith("anchor-"):
        from scripts.generalist_anchor_data import ACTORS as anchored, DESIGN, PIN as enrollment, EVAL_LIMIT

        if (arm not in anchored or split not in {"development", "calculator-exhibits", "calculator-tatqa"}
                or width != 8 or protocol not in {"thinking","thinking-long"} or read(enrollment)["design"] != digest(DESIGN)):
            raise ValueError("Different ordinary-anchor evaluation")
        group_budget = EVAL_LIMIT
        if protocol == "thinking-long":
            from scripts.generalist_anchor_transfer import LIMIT, verify

            verify()
            additional_budget = LIMIT
    elif arm.startswith("delivery-"):
        from scripts.generalist_delivery_fit import EVAL_LIMIT

        group_budget = EVAL_LIMIT
        if split == "finance-interventions":
            from scripts.generalist_delivery_tool_returns import ACTORS, DESIGN, ENROLL, LIMIT

            registration = read(ENROLL)
            if (arm not in ACTORS[2:] or protocol != "thinking" or width != 8
                    or registration["design"] != digest(DESIGN)
                    or registration["sources"] != digest(ROOT / "finance-interventions.json")):
                raise ValueError("Different financial tool-return intervention")
            additional_budget = ("delivery-tool-returns", LIMIT)
    elif split == "calculator-tatqa":
        from scripts import generalist_calculator_transfer as cross_publisher

        if (
            width != 8
            or protocol != "thinking"
            or arm not in pin["actors"]
            or pin["design"] != digest(cross_publisher.DESIGN)
        ):
            raise ValueError(
                "Unregistered cross-publisher reader, protocol, width or design"
            )
        group_budget = cross_publisher.BUDGET
    elif arm.startswith("grounded-"):
        from scripts.generalist_grounded_work import EVAL_BUDGET

        group_budget = EVAL_BUDGET
    elif split == "calculator-exhibits" or arm.startswith("calculator-"):
        from scripts.generalist_calculator_fit import EVAL_BUDGET

        group_budget = EVAL_BUDGET
    elif split == "training-errors" and protocol == "thinking-long":
        group_budget = ("generalist-native-demonstrations", 1800)
    elif (
        arm == "seed-28019-3072-q8"
        and split == "development"
        and protocol == "thinking"
    ):
        group_budget = SUPERVISED_REPLICA
    elif (
        arm == "preference-12031-2048-q8-once"
        and split == "development"
        and protocol == "thinking"
    ):
        group_budget = ("generalist-selected-single-visit", 210)
    elif (
        arm
        in {
            "distilled-28019-4096-q8",
            "distilled-28019-4096-q8-once",
            "preference-28019-2048-q8-once",
        }
        and split == "development"
        and protocol == "thinking"
    ):
        group_budget = ("generalist-visit-replication", 660)
    elif arm.startswith("revision-") and "-12031-" in arm:
        group_budget = ("generalist-verified-revision-first-eval", 2000)
    elif arm.startswith("procedure-exact-"):
        group_budget = PROCEDURE_EXACT
    elif arm.startswith("procedure-transfer-"):
        group_budget = PROCEDURE_TRANSFER
    elif arm.startswith("average-"):
        group_budget = WEIGHT_AVERAGE
    elif direct and arm == "strong-q4":
        group_budget = ("generalist-strong-direct", 900)
    elif direct:
        group_budget = ("generalist-native-direct", 660)
    elif reserved:
        group_budget = ("generalist-answer-reservation", 900)
    elif split == "seed-proposals":
        group_budget = ("generalist-independent-proposals", 900)
    elif queued:
        group_budget = ("generalist-queued-service", 600)
    elif arm == "strong-q4" and split == "development":
        group_budget = ("generalist-strong-development", 900)
    with (
        worker(
            "fit" if teaching else "eval",
            f"generate-{arm}-{split}-{protocol}-b{width}",
            root=ledger,
            budgets=limits,
            group_budget=group_budget,
            additional_budget=additional_budget,
        ) as guard,
        ExitStack() as resources,
    ):
        start = time.monotonic()
        restore_seconds = 0.0
        if arm == "strong-q4":
            from scripts.generalist_judge import judge_weights

            resources.enter_context(judge_weights())
            restore_seconds = time.monotonic() - start
        model, tok, model_identity, bits, _ = load_arm(arm)
        stops = [
            tok.encode(token, add_special_tokens=False)
            for token in ("<|endoftext|>", "<|im_end|>")
        ]
        if stops != [[248044], [248046]]:
            raise ValueError("Tokenizer differs from the registered stopping policy")
        tok.eos_token_ids = [s[0] for s in stops]
        load_seconds = time.monotonic() - start
        identity = {
            "model": model_identity,
            "quantization": "bf16" if bits is None else f"int{bits}/g64",
            "cohort": pin["sha256"],
            "protocol": protocol,
            "width": width,
            "stops": sorted(tok.eos_token_ids),
        }
        direct_prompts = {}
        if direct:
            for row in rows:
                if contract:
                    from loopqwen.generalist_cli import prompt_ids

                    direct_prompts[row["id"]] = prompt_ids(tok, row["prompt"], True, describe_calculator=True)
                    continue
                rendered = tok.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if not rendered.endswith("<think>\n\n</think>\n\n"):
                    raise ValueError("Missing direct-answer boundary")
                direct_prompts[row["id"]] = tok.encode(rendered)
            fingerprint = hashlib.sha256(
                json.dumps(
                    list(direct_prompts.values()), separators=(",", ":")
                ).encode()
            ).hexdigest()
            expected = (
                pin["direct_prompt_ids_sha256"]
                if teaching or practical
                else "99ea243bc7bc2016179900f3a5791abf5455b73e02b7071d9c24c78d29e57c41"
            )
            if fingerprint != expected:
                raise ValueError(
                    "Direct token cohort differs from the independently rendered native templates"
                )
            identity["prompt_ids_sha256"] = fingerprint
            identity["design"] = digest(
                proposals.DESIGN if teaching else ROOT / (split + ".md") if practical else ROOT / "native-direct.md"
            )
            if arm == "strong-q4" and not teaching and not practical:
                identity["practical_extension"] = digest(ROOT / "strong-direct.md")
        if crossed:
            from loopqwen.generalist_cli import prompt_ids

            if not direct:
                direct_prompts = {r["id"]: prompt_ids(tok, r["prompt"], False) for r in rows}
            if crossing.fingerprint(list(direct_prompts.values())) != cross_pin["missing_prompt_tokens"][split]:
                raise ValueError("Crossed prompt token IDs differ")
            identity["paired_prompt_design"] = digest(crossing.PIN)
            identity["prompt_ids_sha256"] = cross_pin["missing_prompt_tokens"][split]
        if reserved:
            from scripts.generalist_answer_reserve import RESERVED, generate_reserved

            identity["reserved_tokens_including_delimiter"] = RESERVED
        window = 56 if queued else width
        if queued:
            identity["admission_window"] = window
        for i in range(0, len(rows), window):
            dest = root / f"{i:04d}.json"
            group = rows[i : i + window]
            if dest.exists():
                previous = read(dest)
                if previous["identity"] != identity or [
                    r["id"] for r in previous["rows"]
                ] != [r["id"] for r in group]:
                    raise ValueError(dest)
                continue
            guard()
            prompts = (
                [direct_prompts[r["id"]] for r in group]
                if direct or crossed
                else [
                    r["prompt_ids"]
                    if protocol.startswith("thinking")
                    else tok.encode(r["prompt"] + "\nAnswer:")
                    for r in group
                ]
            )
            caps = [
                max(r["cap"], 1024) if protocol == "thinking-long" else r["cap"]
                for r in group
            ]
            mx.synchronize()
            begin = time.monotonic()
            decoder = generate_reserved if reserved else batch_generate
            generated = decoder(
                model,
                tok,
                prompts,
                max_tokens=caps,
                return_token_ids=True,
                prefill_batch_size=min(4, width),
                completion_batch_size=width,
                prefill_step_size=192,
            )
            if reserved:
                generated, boundaries = generated
            mx.synchronize()
            seconds = time.monotonic() - begin
            results = []
            for r, p, ids, cap in zip(
                group, prompts, generated.token_ids, caps, strict=True
            ):
                text = tok.decode(ids)
                results.append(
                    {
                        "id": r["id"],
                        "family": r["family"],
                        "group": r["group"],
                        "prompt_tokens": len(p),
                        "ids": ids,
                        "text": text,
                        "visible": text.partition("</think>")[2].strip()
                        if protocol.startswith("thinking")
                        else text.strip(),
                        "closed_thought": "</think>" in text,
                        "capped": len(ids) >= cap,
                    }
                )
            if reserved:
                for result, boundary in zip(results, boundaries, strict=True):
                    result["answer_boundary"] = boundary
            save(
                dest,
                {
                    "identity": identity,
                    "rows": results,
                    "load_seconds": load_seconds,
                    **({"weight_restore_or_verification_seconds": restore_seconds}
                       if practical else {}),
                    "batch_seconds": seconds,
                    "performance": asdict(generated.stats),
                    "peak_mlx": mx.get_peak_memory(),
                },
            )
            print(arm, split, i + len(group), round(seconds, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument(
        "split",
        choices=(
            "development",
            "confirmation",
            "transfer",
            "field",
            "finance-interventions",
            "calculator-exhibits",
            "calculator-tatqa",
            "delivery-pairs",
            "service-forks",
            "report-context",
            "calendar-handoff",
            "clearance-return",
            "operand-visit",
            "publisher-service",
            "publisher-scalar-service",
            "publisher-calculator-contract",
            "training-errors",
            "seed-proposals",
            "strong-content-training",
        ),
    )
    p.add_argument("--width", type=int, default=8)
    p.add_argument(
        "--protocol",
        choices=(
            "thinking",
            "thinking-long",
            "thinking-queued",
            "thinking-reserve",
            "plain",
            "native-direct",
        ),
        default="thinking",
    )
    run(**vars(p.parse_args()))
