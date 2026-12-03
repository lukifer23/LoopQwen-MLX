"""Native batched generation with exact cohort pins and restartable per-batch receipts."""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import mlx.core as mx
from mlx_lm.generate import batch_generate
from loopqwen.generalist import load_native
from loopqwen.io import read, save, digest
from scripts.generalist_material import ROOT, OUT, DATA
from scripts.generalist_fit import RELEASE, BUDGET
from scripts.middle_depth_budget import worker


def run(arm, split, width=8, protocol="thinking"):
    pin = read(ROOT / "panels.json")["splits"][split]
    path = DATA / (split + ".json")
    if digest(path) != pin["sha256"]:
        raise ValueError("cohort changed")
    rows = read(path)
    release = None if arm in ("base", "base-q4") else RELEASE / (arm + ".safetensors")
    root = OUT / "generation" / split / protocol / f"batch-{width}" / arm
    with worker(
        "eval", f"generate-{arm}-{split}-{protocol}-b{width}", root=OUT, budgets=BUDGET
    ) as guard:
        start = time.monotonic()
        model, tok = load_native(
            candidate=release is not None,
            weights=release,
            bits=None if arm == "base" else 4,
        )
        tok.eos_token_ids = [tok.eos_token_id, tok.encode("<|im_end|>")[0]]
        load_seconds = time.monotonic() - start
        identity = dict(
            model=digest(release)
            if release
            else "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
            quantization="bf16" if arm == "base" else "int4/g64",
            cohort=pin["sha256"],
            protocol=protocol,
            width=width,
            stops=sorted(tok.eos_token_ids),
        )
        for i in range(0, len(rows), width):
            dest = root / f"{i:04d}.json"
            group = rows[i : i + width]
            if dest.exists():
                previous = read(dest)
                if previous["identity"] != identity or [
                    r["id"] for r in previous["rows"]
                ] != [r["id"] for r in group]:
                    raise ValueError(dest)
                continue
            guard()
            prompts = [
                r["prompt_ids"]
                if protocol == "thinking"
                else tok.encode(r["prompt"] + "\nAnswer:")
                for r in group
            ]
            caps = [r["cap"] for r in group]
            mx.synchronize()
            begin = time.monotonic()
            generated = batch_generate(
                model,
                tok,
                prompts,
                max_tokens=caps,
                return_token_ids=True,
                prefill_batch_size=min(4, width),
                completion_batch_size=width,
                prefill_step_size=192,
            )
            mx.synchronize()
            seconds = time.monotonic() - begin
            results = []
            for r, p, ids in zip(group, prompts, generated.token_ids, strict=True):
                text = tok.decode(ids)
                results.append(
                    dict(
                        id=r["id"],
                        family=r["family"],
                        group=r["group"],
                        prompt_tokens=len(p),
                        ids=ids,
                        text=text,
                        visible=text.partition("</think>")[2].strip()
                        if protocol == "thinking"
                        else text.strip(),
                        closed_thought="</think>" in text,
                        capped=len(ids) >= r["cap"],
                    )
                )
            save(
                dest,
                dict(
                    identity=identity,
                    rows=results,
                    load_seconds=load_seconds,
                    batch_seconds=seconds,
                    performance=asdict(generated.stats),
                    peak_mlx=mx.get_peak_memory(),
                ),
            )
            print(arm, split, i + len(group), round(seconds, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("split", choices=("development", "confirmation", "transfer"))
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--protocol", choices=("thinking", "plain"), default="thinking")
    run(**vars(p.parse_args()))
