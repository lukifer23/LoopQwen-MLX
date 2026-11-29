"""Restore a standalone v2 beside its verified parent and exercise its bundled CLI."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from loopqwen.io import digest, read, save
from loopqwen.worker import child_lease
from scripts.loopqwen_v2_common import MODELS, REPORT, RUN, charged
from scripts.middle_depth_cold import GUARD
from scripts.middle_depth_standalone import check
from scripts.verify_runtime_wheel import CODE, build

RUNTIME = "fb6d303"
PROBE = "Use the calculator to subtract 18 from 35."
QUAL = RUN / "qualification/restart/step-0001"
DEST = Path("exports/loopqwen-v2")


def export(checkpoint, destination, passes):
    state = read(checkpoint / "state.json")
    path = checkpoint / "adapters.safetensors"
    if digest(path) != state["hashes"][path.name]:
        raise ValueError("Checkpoint identity mismatch")
    parent = MODELS / "loop"
    manifest = check(parent, "loop")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        temp = Path(tmp)
        wheel = build(temp.resolve(), RUNTIME)
        marker = temp / "standalone-middle.json"
        seed = state["identity"]["seed"]
        save(
            marker,
            dict(
                read(parent / marker.name),
                schema=3,
                v2_weights=digest(path),
                v2_passes=passes,
                v2_seed=seed,
            ),
        )
        replacements = {wheel.name: wheel, marker.name: marker, "v2.safetensors": path}
        files = dict(
            manifest["files"], **{k: digest(p) for k, p in replacements.items()}
        )
        if not destination.exists():
            draft = temp / "model"
            subprocess.run(["cp", "-cR", parent, draft], check=True)
            for name, origin in replacements.items():
                shutil.copyfile(origin, draft / name)
            check(draft, "loop", dict(files=files))
            draft.rename(destination)
        check(destination, "loop", dict(files=files))
        return dict(
            files=files,
            depth=passes,
            seed=seed,
            state=digest(checkpoint / "state.json"),
            runtime=RUNTIME,
        )


def cli(directory, tag, stage, prompt=PROBE, follow=None):
    with charged(stage, "cli/" + tag) as guard, TemporaryDirectory() as tmp:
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
                    str(directory.resolve()),
                    "--prompt",
                    prompt,
                    "--tool-format",
                    "qwen",
                    "--calculator",
                    "--max-tokens",
                    "512",
                    "--trace",
                    *(
                        ["--follow-up", follow, "--no-reuse-prefix"]
                        if follow is not None
                        else []
                    ),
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
                    sleep(0.2)
            except BaseException:
                process.terminate()
                raise
            if process.returncode:
                raise RuntimeError(f"Installed CLI exited {process.returncode}")
        result = read(root / "cli.json")
        save(
            REPORT / "cli" / (tag + ".json"),
            dict(
                result=result,
                seconds=monotonic() - start,
                peak=read(root / "metrics.json")["peak_bytes"],
                wheel=digest(wheel),
                prompt=prompt,
            ),
        )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["qualify", "export", "cli"])
    p.add_argument("--checkpoint", type=Path, default=QUAL)
    p.add_argument("--destination", type=Path, default=DEST / "qualification")
    p.add_argument("--passes", type=int, choices=[1, 2], default=2)
    p.add_argument("--tag", default="qualification-k2")
    a = p.parse_args()
    if a.action in ("qualify", "export"):
        manifest = export(a.checkpoint, a.destination, a.passes)
        save(REPORT / "exports" / (a.tag + ".json"), manifest)
    if a.action in ("qualify", "cli"):
        result = cli(
            a.destination, a.tag, "profile" if a.action == "qualify" else "verify"
        )
        if a.action == "qualify":
            turns = result.get("turns", [])
            assert any(t.get("observation") or t.get("observations") for t in turns), (
                result.get("status")
            )
