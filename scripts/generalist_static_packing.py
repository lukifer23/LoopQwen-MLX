"""Compile fixed rank corrections into portable ordinary adapters and time installed streams."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from loopqwen.worker import child_lease
from scripts.generalist_content import content
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_modulation_fit import DEST as MODULATION
from scripts.generalist_modulation_fit import PIN as FIT_PIN
from scripts.generalist_modulation_fit import SEEDS, SOURCE
from scripts.generalist_operand_results import paired_sources
from scripts.generalist_score import grade, instruction_flags
from scripts.generalist_service_scale_fit import PARENT
from scripts.middle_depth_budget import worker

DEST = OUT / "static-packing"
DESIGN = ROOT / "static-packing.md"
PIN = DESIGN.with_suffix(".json")
COHORT = DATA / "development.json"
INSTALL = MODULATION / "install.json"
BUDGET = {"profile": 50, "eval": 2250}


def arm(seed, packed):
    prefix = "packed-static" if packed else "modulation-static"
    return f"{prefix}-{seed}-6144-q8"


def weights(name):
    return RELEASE / (name.removesuffix("-q8") + ".safetensors")


def order():
    return [
        arm(SEEDS[0], False),
        arm(SEEDS[0], True),
        arm(SEEDS[1], True),
        arm(SEEDS[1], False),
        PARENT,
    ]


def runtime():
    record = read(INSTALL)
    folder = Path("outputs") / ("reader-" + record["wheel"][:16])
    wheel = folder / "loopqwen-0.1.0-py3-none-any.whl"
    if digest(wheel) != record["wheel"]:
        raise ValueError("Installed wheel differs")
    return (folder / "env/bin/loopqwen").resolve()


def enroll():
    tokenizer = load(local_snapshot())
    rows = read(COHORT)
    if len(rows) != 224 or any(
        prompt_ids(tokenizer, q["prompt"], False) != q["prompt_ids"] for q in rows
    ):
        raise ValueError("Installed prompt rendering differs from the primary panel")
    pin = {
        "design": digest(DESIGN),
        "cohort": digest(COHORT),
        "installation": digest(INSTALL),
        "training": digest(FIT_PIN),
        "parent": digest(SOURCE),
        "order": order(),
        "implementation": digest(Path(__file__)),
        "budget": BUDGET,
    }
    runtime()
    if PIN.exists() and read(PIN) != pin:
        raise ValueError("Packing registration changed")
    save(PIN, pin)


def checked():
    pin = read(PIN)
    if (
        pin["design"],
        pin["cohort"],
        pin["installation"],
        pin["training"],
        pin["parent"],
        pin["implementation"],
    ) != tuple(map(digest, (DESIGN, COHORT, INSTALL, FIT_PIN, SOURCE, Path(__file__)))):
        raise ValueError("The enrolled sources or implementation changed")
    return pin


def pack(seed):
    checked()
    original = weights(arm(seed, False))
    receipt = read(MODULATION / (arm(seed, False) + "-fit.json"))
    meta = read(original.with_suffix(".json"))
    if (
        digest(original) != receipt["weights"]
        or meta["parent_sha256"] != digest(SOURCE)
        or meta["modulation"] != "static"
    ):
        raise ValueError("Different static or parent release")
    destination = weights(arm(seed, True))
    with worker("profile", "compile-" + str(seed), root=DEST, budgets=BUDGET) as guard:
        start = time.monotonic()
        parent = mx.load(str(SOURCE))
        learned = mx.load(str(original))
        if len(parent) != 133 or len(learned) != 66:
            raise ValueError("Unexpected count of portable factors")
        errors = []
        for key, m in learned.items():
            site = key.removesuffix(".mix")
            a = parent[site + ".lora_a"]
            b = parent[site + ".lora_b"]
            if (
                m.shape != (16, 16)
                or m.dtype != mx.float32
                or a.dtype != mx.float32
                or b.dtype != mx.float32
            ):
                raise ValueError("Unexpected adapter schema")
            diagonal = mx.diag(m)
            cross = mx.tanh(m - mx.diag(diagonal)) / math.sqrt(15)
            scale = mx.tanh(diagonal)
            combined = b + (mx.diag(scale) + cross) @ b
            # Verify coefficients on real input/output coordinates of each trained projection.
            rows = a[:: max(1, a.shape[0] // 64)]
            columns = b[:, :: max(1, b.shape[1] // 64)]
            reference = rows @ columns + (rows * scale + rows @ cross) @ columns
            actual = rows @ combined[:, :: max(1, b.shape[1] // 64)]
            relative = mx.max(mx.abs(reference - actual)) / mx.maximum(
                mx.max(mx.abs(reference)), 1
            )
            error = float(relative)
            if not math.isfinite(error) or error > 1e-5:
                raise ValueError((key, error))
            errors.append(error)
            parent[site + ".lora_b"] = combined
            guard()
        with tempfile.TemporaryDirectory(dir=RELEASE) as folder:
            tmp = Path(folder) / destination.name
            mx.save_safetensors(str(tmp), parent)
            sha = digest(tmp)
            if destination.exists():
                if digest(destination) != sha:
                    raise ValueError("Existing packed release differs")
            else:
                tmp.replace(destination)
        manifest = {
            "sha256": sha,
            "source": digest(original),
            "parent_sha256": digest(SOURCE),
            "derived_updates": 0,
            "trained_source_updates": 6144,
            "registration": digest(PIN),
        }
        save(destination.with_suffix(".json"), manifest)
        save(
            DEST / (arm(seed, True) + "-conversion.json"),
            {
                **manifest,
                "bytes": destination.stat().st_size,
                "sites": len(errors),
                "maximum_relative_factor_error": max(errors),
                "compile_seconds": time.monotonic() - start,
                "peak_mlx": mx.get_peak_memory(),
            },
        )


def stream(name):
    checked()
    source = weights(name)
    sha = digest(source)
    if read(source.with_suffix(".json"))["sha256"] != sha:
        raise ValueError("Release differs")
    cli = runtime()
    directory = DEST / "streams" / name
    directory.mkdir(exist_ok=True, parents=True)
    all_rows = read(COHORT)
    recorded = sorted(directory.glob("[0-9][0-9][0-9].json"))
    for i, p in enumerate(recorded):
        row = read(p)
        if (
            p.stem != f"{i:03}"
            or row["id"] != all_rows[i]["id"]
            or row["release"] != sha
            or row["bits"] != 8
        ):
            raise ValueError("A previous stream changed reader or request")
    if len(recorded) == len(all_rows):
        return
    remaining = all_rows[len(recorded) :]
    with (
        worker(
            "eval",
            "stream-" + name,
            root=DEST,
            budgets=BUDGET,
            group_budget=("stream-" + name, 450),
        ) as guard,
        tempfile.TemporaryDirectory() as tmp,
    ):
        child = child_lease()
        child["env"].pop("PYTHONPATH", None)
        child["env"]["HF_HUB_OFFLINE"] = "1"
        cwd = Path(tmp)
        request = cwd / "public.jsonl"
        request.write_text(
            "".join(
                json.dumps({"id": q["id"], "prompt": q["prompt"]}) + "\n"
                for q in remaining
            )
        )
        cmd = [
            str(cli),
            "generalist",
            "--weights",
            str(source.resolve()),
            "--bits",
            "8",
            "--max-tokens",
            "1024",
            "--calculator",
            "--requests-jsonl",
            str(request),
        ]
        start = time.monotonic()
        count = 0
        charge = directory / (f"attempt-{time.time_ns()}.json")
        with (cwd / "stderr.log").open("w+") as err:
            process = subprocess.Popen(
                cmd, cwd=tmp, text=True, stdout=subprocess.PIPE, stderr=err, **child
            )
            try:
                for line in process.stdout:
                    row = json.loads(line)
                    q = remaining[count]
                    if (
                        row["id"],
                        row["release"],
                        row["bits"],
                        row["prompt_tokens"],
                        row["attention_layer_19_visits"],
                    ) != (q["id"], sha, 8, len(q["prompt_ids"]), 2):
                        raise ValueError(
                            "Installed streaming output differs from enrollment"
                        )
                    save(directory / f"{len(recorded) + count:03}.json", row)
                    count += 1
                    guard()
                if process.wait() != 0 or count != len(remaining):
                    err.seek(0)
                    raise RuntimeError(f"Installed stream failed: {err.read()[-1200:]}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                save(
                    charge,
                    {
                        "elapsed": time.monotonic() - start,
                        "start_index": len(recorded),
                        "answers": count,
                        "release": sha,
                        "exit": process.returncode,
                    },
                )


def outcomes(name):
    directory = DEST / "streams" / name
    rows = [read(p) for p in sorted(directory.glob("[0-9][0-9][0-9].json"))]
    cases = read(COHORT)
    if len(rows) != 224:
        return None
    authored = [
        {"answer": r["answer"], "gold": q["gold"]}
        for q, r in zip(cases, rows, strict=True)
        if q["grader"] == "ifeval"
    ]
    strict = iter(instruction_flags(authored))
    answers = {}
    for q, r in zip(cases, rows, strict=True):
        if q["id"] != r["id"]:
            raise ValueError("Misaligned installed output")
        if q["grader"] == "ifeval":
            exact = next(strict)
            screened = exact and r["finished"]
        else:
            exact = grade(q, r["answer"])
            screened = content(q, r["answer"])
        answers[q["id"]] = {
            "family": q["family"],
            "group": q["group"],
            "content": bool(screened),
            "exact": bool(exact and r["finished"]),
            "finished_content": bool(screened and r["finished"]),
        }
    timing = sum(read(p)["elapsed"] for p in directory.glob("attempt-*.json"))
    return (
        answers,
        {
            "seconds": timing,
            "loads": sum(r["load_seconds"] for r in rows),
            "served_seconds": sum(r["service_seconds"] for r in rows),
            "tokens": sum(r["generated_tokens"] for r in rows),
            "unfinished": sum(not r["finished"] for r in rows),
            "strict": sum(v["exact"] for v in answers.values()),
            "content": sum(v["content"] for v in answers.values()),
            "finished_content": sum(v["finished_content"] for v in answers.values()),
            "raw_sha256": hashlib.sha256(
                "".join(
                    digest(p) for p in sorted(directory.glob("[0-9][0-9][0-9].json"))
                ).encode()
            ).hexdigest(),
        },
        rows,
    )


def report():
    checked()
    measured = {a: v for a in order() if (v := outcomes(a)) is not None}
    effects = {}
    for seed in SEEDS:
        source, packed = arm(seed, False), arm(seed, True)
        if {source, packed} <= measured.keys():
            (base, bc, br), (candidate, cc, cr) = measured[source], measured[packed]
            delta = paired_sources([(candidate, base)], "content")
            effects[str(seed)] = {
                "content": delta,
                "finished_content": paired_sources(
                    [(candidate, base)], "finished_content"
                ),
                "strict": paired_sources([(candidate, base)], "exact"),
                "time_ratio": cc["seconds"] / bc["seconds"],
                "different_visible": sum(
                    a["answer"] != b["answer"] for a, b in zip(br, cr, strict=True)
                ),
                "systems_pass": delta["interval"][0] >= -0.03
                and cc["seconds"] <= 0.75 * bc["seconds"],
            }
    save(
        DEST / "result.json",
        {
            "registration": digest(PIN),
            "readers": {a: v[1] for a, v in measured.items()},
            "pairs": effects,
            "replicated": len(effects) == 2
            and all(r["systems_pass"] for r in effects.values()),
        },
    )
    print(
        {a: (v[1]["content"], round(v[1]["seconds"], 2)) for a, v in measured.items()},
        flush=True,
    )


def campaign():
    checked()
    failures = {}
    commands = [("pack", str(seed)) for seed in SEEDS] + [
        ("stream", n) for n in order()
    ]
    for action, name in commands:
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.generalist_static_packing", action, name],
            check=False,
        )
        if proc.returncode:
            failures[action + "/" + name] = proc.returncode
        if action == "stream":
            report()
        save(
            DEST / "disposition.json",
            {"failures": failures, "last_finished_command": [action, name]},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enroll", "pack", "stream", "run", "report"))
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.action == "pack" and args.name in map(str, SEEDS):
        pack(int(args.name))
    elif args.action == "stream" and args.name in order():
        stream(args.name)
    elif args.name is None and args.action in ("enroll", "run", "report"):
        {"enroll": enroll, "run": campaign, "report": report}[args.action]()
    else:
        parser.error("Unknown static reader or order")
