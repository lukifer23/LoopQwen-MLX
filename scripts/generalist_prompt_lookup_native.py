"""Measure width-one text drafts on the same warm hybrid reader and registered prompts."""

import argparse
import json
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.prompt_lookup import greedy
from loopqwen.worker import child_lease
from scripts.generalist_evaluate import load_arm, serving_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.middle_depth_budget import worker

ARMS = ("preference-12031-2048-q8", "preference-28019-2048-q8", "base")
DESIGN = ROOT / "prompt-lookup.md"


def timing(arm):
    evidence = read(OUT / "prompt-lookup.json")
    panel = DATA / "development.json"
    if not evidence["run_native_timing"] or (
        evidence["cohort"],
        evidence["design"],
    ) != (digest(panel), digest(DESIGN)):
        raise ValueError("The archived output prerequisite has not qualified")
    seen = Counter()
    rows = []
    for r in read(panel):
        seen[r["family"]] += 1
        if seen[r["family"]] <= 4:
            rows.append(r)
    if len(rows) != 28 or len(seen) != 7:
        raise ValueError("Incomplete enrollment")
    cli = Path("outputs/generalist-demo-env-stream/bin/loopqwen").resolve()
    wheel = Path("outputs/generalist-wheel-stream/loopqwen-0.1.0-py3-none-any.whl")
    dest = OUT / "prompt-lookup" / (arm + ".json")
    with worker(
        "eval",
        "prompt-lookup/" + arm,
        root=OUT,
        budgets=BUDGET,
        group_budget=("generalist-prompt-lookup", 600),
    ) as guard:
        start = time.monotonic()
        model, tok, identity, bits, _ = load_arm(arm)
        mx.synchronize()
        load_seconds = time.monotonic() - start
        ident = {
            "model": identity,
            "bits": bits or 16,
            "cohort": digest(panel),
            "design": digest(DESIGN),
            "implementation": digest(Path("loopqwen/prompt_lookup.py")),
            "wheel": digest(wheel),
        }
        result = (
            read(dest)
            if dest.exists()
            else {
                "identity": ident,
                "load_seconds": load_seconds,
                "requests": {},
                "installed_runs": [],
            }
        )
        if result["identity"] != ident:
            raise ValueError("Native comparison identity changed")
        stops = {
            tok.encode(t, add_special_tokens=False)[0]
            for t in ("<|endoftext|>", "<|im_end|>")
        }
        if stops != {248044, 248046}:
            raise ValueError("Unexpected native stops")
        for i, row in enumerate(rows):
            p = prompt_ids(tok, row["prompt"], False)
            if p != row["prompt_ids"]:
                raise ValueError(row["id"])
            record = result["requests"].setdefault(
                row["id"], {"family": row["family"], "cap": row["cap"]}
            )
            order = ("ordinary", "lookup") if i % 2 == 0 else ("lookup", "ordinary")
            for mode in order:
                if mode in record:
                    continue
                guard(force=True)
                mx.synchronize()
                t = time.monotonic()
                ids, counts = greedy(
                    model, p, row["cap"], stops, lookup=mode == "lookup"
                )
                dt = time.monotonic() - t
                record[mode] = {
                    "tokens": ids,
                    "seconds": dt,
                    "finished": len(ids) < row["cap"],
                    **counts,
                }
                save(dest, result)
        del model
        mx.clear_cache()
        # Execute the public wheel with the same caps and compare its visible and
        # internal text. The CLI returns text and token count rather than token IDs.
        release, _ = serving_arm(arm)
        options = ["--weights", str(release.resolve())] if release else ["--base"]
        bycap = defaultdict(list)
        for r in rows:
            if "installed" not in result["requests"][r["id"]]:
                bycap[r["cap"]].append(r)
        with tempfile.TemporaryDirectory() as folder:
            for cap, subset in bycap.items():
                guard(force=True)
                cmd = [
                    str(cli),
                    "generalist",
                    *options,
                    "--bits",
                    str(bits or 16),
                    "--max-tokens",
                    str(cap),
                    "--requests-jsonl",
                    "-",
                ]
                kwargs = child_lease()
                kwargs["env"].pop("PYTHONPATH", None)
                kwargs["env"]["HF_HUB_OFFLINE"] = "1"
                start = time.monotonic()
                proc = subprocess.run(
                    cmd,
                    check=False,
                    input="".join(
                        json.dumps({"id": r["id"], "prompt": r["prompt"]}) + "\n"
                        for r in subset
                    ),
                    text=True,
                    capture_output=True,
                    cwd=folder,
                    **kwargs,
                )
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-2000:])
                result["installed_runs"].append(
                    {
                        "cap": cap,
                        "requests": len(subset),
                        "process_seconds": time.monotonic() - start,
                    }
                )
                for r, line in zip(subset, proc.stdout.splitlines(), strict=True):
                    answer = json.loads(line)
                    if (answer["release"], answer["id"], answer["bits"]) != (
                        identity,
                        r["id"],
                        bits or 16,
                    ):
                        raise ValueError("Foreign installed reply")
                    result["requests"][r["id"]]["installed"] = answer
                save(dest, result)
        records = list(result["requests"].values())
        elapsed = {
            k: sum(
                r[k]["seconds" if k != "installed" else "service_seconds"]
                for r in records
            )
            for k in ("ordinary", "lookup", "installed")
        }
        same = sum(r["ordinary"]["tokens"] == r["lookup"]["tokens"] for r in records)
        same_installed = sum(
            r["installed"]["text"] == tok.decode(r["lookup"]["tokens"])
            and r["installed"]["generated_tokens"] == len(r["lookup"]["tokens"])
            and r["installed"]["finished"] == r["lookup"]["finished"]
            for r in records
        )
        result["summary"] = {
            "requests": len(rows),
            "equal_native_tokens": same,
            "equal_installed_text_count_and_stop": same_installed,
            "service_seconds": elapsed,
            "passes": same == same_installed == len(rows)
            and elapsed["lookup"]
            <= 0.85 * min(elapsed["ordinary"], elapsed["installed"]),
        }
        save(dest, result)
        print(arm, result["summary"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    timing(cli.parse_args().arm)
