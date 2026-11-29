"""Materialize a verified v2.1 standalone bundle from a stored generation."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import mlx.core as mx

from loopqwen import REVISION
from loopqwen.io import digest, read, save
from loopqwen.store import Store, load_config
from loopqwen.worker import child_lease
from scripts.loopqwen_v21_common import EXPORTS, MODELS, SEED, charged
from scripts.middle_depth_cold import GUARD
from scripts.verify_runtime_wheel import CODE, build

OUT = Path("docs/measurements/loopqwen-v21/exports")
PROBE = "Use the calculator to subtract 18 from 35."


def generation(store, lineage, requested):
    ref = store.get_ref(f"lineages/{lineage}/latest")
    if not ref:
        raise SystemExit("No fitted generation for " + lineage)
    manifest = requested or ref["manifest"]
    destination = store.root / "working" / ("export-source-" + manifest[:12])
    if not destination.exists():
        store.materialize(manifest, destination)
    return destination, manifest


def export(lineage, requested, name, passes, registers=False):
    config = load_config()
    store = Store(config["root"], config)
    source, manifest = generation(store, lineage, requested)
    state = read(source / "state.json")
    destination = EXPORTS / name
    if destination.exists():
        raise SystemExit("Export exists: " + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    base = MODELS / "base"
    subprocess.run(["cp", "-cR", str(base), str(destination)], check=True)
    weights = mx.load(str(source / "adapters.safetensors"))
    serving = {
        key: value for key, value in weights.items() if not key.startswith("state_readout.")
    }
    mx.save_safetensors(str(destination / "v21.safetensors"), serving)
    policy = {
        "schema": 1,
        "base_revision": REVISION,
        "architecture": {"prelude": [0, 4], "body": [4, 16], "coda": [16, 24]},
        "passes": passes,
        "registers": registers,
        "alpha_init": 0.2,
        "seed": SEED,
        "step": state["step"],
        "generation": manifest,
        "weights": digest(destination / "v21.safetensors"),
        "trainable": len(serving),
    }
    save(destination / "v21.json", policy)
    save(
        destination / "standalone-middle.json",
        {
            "schema": 5,
            "arm": "loop",
            "base_revision": REVISION,
            "policy_sha256": digest(destination / "v21.json"),
            "v21_weights": policy["weights"],
            "v21_passes": passes,
        },
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with TemporaryDirectory(dir=destination.parent) as tmp:
        wheel = build(Path(tmp), revision)
        for old in destination.glob("*.whl"):
            old.unlink()
        shutil.copyfile(wheel, destination / wheel.name)
    files = {
        str(path.relative_to(destination)): digest(path)
        for path in sorted(destination.rglob("*"))
        if path.is_file()
    }
    save(destination / "v21-files.json", {"files": files, "revision": revision})
    receipt = {
        "lineage": lineage,
        "generation": manifest,
        "step": state["step"],
        "passes": passes,
        "directory": str(destination),
        "files": len(files),
        "inventory": digest(destination / "v21-files.json"),
        "weights": policy["weights"],
        "wheel": next(destination.glob("*.whl")).name,
        "revision": revision,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / (name + ".json"), receipt)
    return receipt


def cli(directory, tag, prompt=PROBE):
    directory = Path(directory).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    with charged("verify", "cli/" + tag) as guard, TemporaryDirectory() as tmp:
        root = Path(tmp)
        (wheel,) = directory.glob("*.whl")
        site = root / "site"
        subprocess.run(
            ["uv", "pip", "install", "--offline", "--no-deps", "--target", site, wheel],
            check=True,
        )
        settings = child_lease()
        env = dict(
            settings.pop("env"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            LOOPQWEN_COLD_METRICS=str(root / "metrics.json"),
        )
        start = monotonic()
        with (
            (root / "cli.json").open("w") as stream,
            subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    GUARD + CODE,
                    str(site),
                    "ask",
                    "--checkpoint",
                    str(directory),
                    "--prompt",
                    prompt,
                    "--tool-format",
                    "qwen",
                    "--calculator",
                    "--max-tokens",
                    "160",
                    "--trace",
                ],
                cwd=root,
                env=env,
                stdout=stream,
                **settings,
            ) as process,
        ):
            try:
                while process.poll() is None:
                    guard()
            finally:
                if process.poll() is None:
                    process.terminate()
        payload = json.loads((root / "cli.json").read_text())
        exchanges = payload.get("exchanges", [payload])
        turns = [turn for exchange in exchanges for turn in exchange.get("turns", [])]
        result = {
            "tag": tag,
            "directory": str(directory),
            "seconds": monotonic() - start,
            "status": exchanges[-1].get("status"),
            "answer": exchanges[-1].get("answer"),
            "turns": turns,
            "result": payload,
        }
        save(OUT / (tag + ".json"), result)
        observations = [turn.get("observations", []) for turn in turns]
        if not any(observations) and not any("observation" in turn for turn in turns):
            raise ValueError("No live callback in the installed run")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lineage", nargs="?", default="mechanism/seed2141")
    parser.add_argument("--generation")
    parser.add_argument("--name", default="mechanism-k3")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--registers", action="store_true")
    parser.add_argument("--cli", action="store_true")
    args = parser.parse_args()
    receipt = export(
        args.lineage, args.generation, args.name, args.passes, args.registers
    )
    if args.cli:
        receipt["cli"] = cli(EXPORTS / args.name, args.name + "-cli")
        save(OUT / (args.name + ".json"), receipt)
    print(json.dumps(receipt, indent=1))
