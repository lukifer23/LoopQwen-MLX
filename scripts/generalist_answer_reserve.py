"""Reserve a fixed part of greedy generation for the user-visible answer."""

from dataclasses import dataclass

import mlx.core as mx
from mlx_lm.generate import BatchGenerator, BatchResponse

CLOSE = 248069
RESERVED = 64


@dataclass
class AnswerBoundary:
    prompt_tokens: int
    cap: int
    natural_token: int | None = None

    def __call__(self, tokens, logits):
        if tokens.shape[-1] != self.prompt_tokens + self.cap - RESERVED:
            return logits
        if bool(mx.any(tokens[self.prompt_tokens :] == CLOSE).item()):
            return logits
        self.natural_token = int(mx.argmax(logits, axis=-1).item())
        forced = mx.full_like(logits, -float("inf"))
        forced[..., CLOSE] = 0
        return forced


def generate_reserved(
    model, tokenizer, prompts, *, max_tokens, return_token_ids, **batch_options
):
    if not return_token_ids or any(cap <= RESERVED for cap in max_tokens):
        raise ValueError(
            "Reservation requires full token records and a longer total cap"
        )
    if tokenizer.encode("</think>", add_special_tokens=False) != [CLOSE]:
        raise ValueError("Different thought delimiter")
    boundaries = [
        AnswerBoundary(len(p), cap) for p, cap in zip(prompts, max_tokens, strict=True)
    ]
    generator = BatchGenerator(
        model, stop_tokens=[[t] for t in tokenizer.eos_token_ids], **batch_options
    )
    try:
        uids = generator.insert(
            prompts, max_tokens, logits_processors=[[b] for b in boundaries]
        )
        results = {uid: [] for uid in uids}
        with generator.stats() as stats:
            while responses := generator.next_generated():
                for response in responses:
                    if response.finish_reason != "stop":
                        results[response.uid].append(response.token)
    finally:
        generator.close()
    ids = [results[uid] for uid in uids]
    metadata = []
    for seq, boundary in zip(ids, boundaries, strict=True):
        cursor = boundary.cap - RESERVED
        forced = len(seq) > cursor and CLOSE not in seq[:cursor]
        if forced and (seq[cursor] != CLOSE or boundary.natural_token is None):
            raise ValueError(
                "Native decoder failed to close an open thought at the registered boundary"
            )
        if not forced and len(seq) > cursor and boundary.natural_token is not None:
            raise ValueError("Native decoder altered a previously closed thought")
        metadata.append(
            {
                "offset": cursor,
                "applied": forced,
                "natural_token": boundary.natural_token if forced else None,
            }
        )
    return BatchResponse(
        [tokenizer.decode(seq) for seq in ids], stats, None, ids
    ), metadata


def summarize(arm):
    from loopqwen.io import digest, read, save
    from scripts.generalist_material import DATA, OUT, ROOT

    panel = DATA / "development.json"
    panel_hash = digest(panel)
    items = read(panel)
    if panel_hash != read(ROOT / "panels.json")["splits"]["development"]["sha256"]:
        raise ValueError("Development cohort differs")
    records = {}
    batches = {}
    for protocol in ("thinking", "thinking-reserve"):
        batch_paths = sorted(
            (OUT / "generation/development" / protocol / "batch-8" / arm).glob("*.json")
        )
        raw = []
        batches[protocol] = {}
        for p in batch_paths:
            batch = read(p)
            if (
                batch["identity"]["cohort"] != panel_hash
                or batch["identity"]["protocol"] != protocol
            ):
                raise ValueError(p)
            batches[protocol][p.name] = digest(p)
            raw.extend(batch["rows"])
        grade = read(
            OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
        )["rows"]
        if [r["id"] for r in raw] != [g["id"] for g in items] or [
            r["id"] for r in grade
        ] != [g["id"] for g in items]:
            raise ValueError("Source identities differ")
        records[protocol] = list(zip(raw, grade, strict=True))

    cases = []
    for item, (old, previous), (new, current) in zip(
        items, *records.values(), strict=True
    ):
        boundary = new["answer_boundary"]
        k = boundary["offset"]
        if k != item["cap"] - RESERVED:
            raise ValueError("Changed answer reservation")
        applied = boundary["applied"]
        # Equality of post-boundary outcomes is not required for this comparison.
        # For a request that terminated early, compare its actual full short prefix.
        common = new["ids"][:k] == old["ids"][:k]
        cases.append(
            {
                "id": item["id"],
                "group": item["group"],
                "family": item["family"],
                "applied": applied,
                "natural_choice": boundary["natural_token"],
                "prefix_matched": common,
                "earlier_closure": CLOSE in new["ids"][:k],
                "same_output": new["ids"] == old["ids"],
                "previous_correct": previous["primary"],
                "current_correct": current["primary"],
                "previous_capped": old["capped"],
                "current_capped": new["capped"],
                "delivered": bool(new["visible"]),
            }
        )
    subsets = {
        "all": cases,
        "forced": [r for r in cases if r["applied"]],
        "forced_prefix_matched": [
            r for r in cases if r["applied"] and r["prefix_matched"]
        ],
        "unforced": [r for r in cases if not r["applied"]],
    }
    counts = {
        tag: {
            "requests": len(rows),
            "rescues": sum(
                r["current_correct"] and not r["previous_correct"] for r in rows
            ),
            "spoils": sum(
                not r["current_correct"] and r["previous_correct"] for r in rows
            ),
            "both_correct": sum(
                r["current_correct"] and r["previous_correct"] for r in rows
            ),
            "both_wrong": sum(
                not r["current_correct"] and not r["previous_correct"] for r in rows
            ),
            **{
                key: sum(r[key] for r in rows)
                for key in (
                    "earlier_closure",
                    "prefix_matched",
                    "same_output",
                    "delivered",
                    "current_capped",
                    "previous_capped",
                )
            },
        }
        for tag, rows in subsets.items()
    }
    name = arm if arm == "base" else arm + "-vs-" + arm
    effects_path = (
        OUT / "comparison/development/thinking-reserve" / (name + "-vs-thinking.json")
    )
    effects = read(effects_path)
    primary = effects["primary"]
    passed = (
        primary["macro_gain"] >= 0.05
        and primary["interval"][0] > 0
        and min(f["gain"] for f in primary["families"].values()) >= -0.03
        and effects["screen"]["macro_gain"] > 0
        and effects["service"]["relative_time"] <= 1.10
    )
    save(
        OUT / "answer-reservation" / (arm + ".json"),
        {
            "registered": digest(ROOT / "answer-reservation.md"),
            "paired_comparison": digest(effects_path),
            "batches": batches,
            "counts": counts,
            "passes_deployment_threshold": passed,
            "cases": cases,
        },
    )
    print(arm, counts["all"], counts["forced_prefix_matched"], passed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    summarize(parser.parse_args().arm)
