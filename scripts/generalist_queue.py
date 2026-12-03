"""Account for native decode occupancy and output drift at two admission windows."""

import argparse

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT, ROOT


def summarize(arm):
    model = {}
    streams = []
    for protocol in ("thinking", "thinking-queued"):
        folder = OUT / "generation/development" / protocol / "batch-8" / arm
        paths = sorted(folder.glob("*.json"))
        batches = [read(p) for p in paths]
        width = 8 if protocol == "thinking" else 56
        if [len(b["rows"]) for b in batches] != [width] * (224 // width):
            raise ValueError(f"Incomplete {protocol} serving panel")
        rows = [r for b in batches for r in b["rows"]]
        streams.append(rows)
        if len({r["id"] for r in rows}) != 224:
            raise ValueError("Request identity is duplicated")
        stats = [b["performance"] for b in batches]
        totals = {
            key: sum(s[key] for s in stats)
            for key in (
                "prompt_tokens",
                "generation_tokens",
                "generation_steps",
                "prompt_time",
                "decode_time",
            )
        }
        model[protocol] = {
            **totals,
            "responses_per_decode_step": totals["generation_tokens"]
            / totals["generation_steps"],
            "service_seconds": sum(b["batch_seconds"] for b in batches),
            "peak_mlx_bytes": max(b["peak_mlx"] for b in batches),
            "capped": sum(r["capped"] for r in rows),
            "batches": {p.name: digest(p) for p in paths},
        }
        for batch in batches:
            ident = batch["identity"]
            if (
                ident["protocol"] != protocol
                or ident.get("admission_window", 8) != width
            ):
                raise ValueError("Generation admission protocol differs")
            common = {
                k: ident[k]
                for k in ("model", "quantization", "cohort", "stops", "width")
            }
            if "identity" in model and model["identity"] != common:
                raise ValueError(
                    "Queue comparison changed the model, cohort, precision, stops or decoder width"
                )
            model["identity"] = common
    old, new = streams
    if any(
        (a["id"], a["prompt_tokens"]) != (b["id"], b["prompt_tokens"])
        for a, b in zip(old, new, strict=True)
    ):
        raise ValueError("Ordered input mismatch")
    model["identical_token_sequences"] = sum(
        a["ids"] == b["ids"] for a, b in zip(old, new, strict=True)
    )
    name = arm if arm == "base" else arm + "-vs-" + arm
    path = OUT / "comparison/development/thinking-queued" / (name + "-vs-thinking.json")
    paired = read(path)
    if (
        paired["candidate"] != arm
        or paired["control"] != arm
        or paired["control_protocol"] != "thinking"
    ):
        raise ValueError("Expected the paired same-weight comparison")
    model["paired_comparison_sha256"] = digest(path)
    model["study"] = digest(ROOT / "queued-service.md")
    model["qualifies"] = paired["service"]["relative_time"] <= 0.8 and all(
        paired[k]["interval"][0] > -0.03 for k in ("primary", "screen")
    )
    save(OUT / "queued-service" / (arm + ".json"), model)
    print(
        arm,
        model["qualifies"],
        model["identical_token_sequences"],
        [(k, model[k]["service_seconds"]) for k in ("thinking", "thinking-queued")],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm")
    summarize(cli.parse_args().arm)
