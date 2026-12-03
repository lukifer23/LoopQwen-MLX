"""Rebuild and install the exact wheel measured on the two document editions."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from loopqwen.io import digest, read
from scripts.generalist_material import OUT
from scripts.verify_runtime_wheel import ROOT, build

REVISION = "4340d2a1ff4f0f4404e0b0d3bd9ded48cc065dfc"
EPOCH = 1796298008
DEFAULT = Path("outputs/generalist-checked-documents")


def install(
    destination, offline=True, *, aligned=False, calculator=False, manifest=None
):
    destination = destination.resolve()
    destination.mkdir(exist_ok=True, parents=True)
    recorded = read(OUT / "checked-equations/installed-documents.json")
    revision, epoch = REVISION, EPOCH
    sources = ("pyproject.toml", "loopqwen")
    if aligned or calculator or manifest:
        if manifest is None:
            name = "audio/install.json" if calculator else "alignment-install.json"
            manifest = OUT / "calculator-learning" / name
        recorded = read(manifest)
        revision, epoch = recorded["revision"], recorded["epoch"]
        sources = ("pyproject.toml", "README.md", "LICENSE", "loopqwen")
    dependencies = recorded["requirements"] if manifest else recorded["dependencies"]
    mode = ["--offline"] if offline else []
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for name in ("uv.lock", "pyproject.toml"):
            (root / name).write_bytes(
                subprocess.check_output(
                    ["git", "show", revision + ":" + name], cwd=ROOT
                )
            )
        wheel = build(
            root,
            revision,
            epoch=epoch,
            sources=sources,
            offline=offline,
        )
        if digest(wheel) != recorded["wheel"]:
            raise ValueError("Rebuilt wheel differs from the installed experiment")
        target = destination / wheel.name
        if target.exists() and digest(target) != recorded["wheel"]:
            raise ValueError(f"Different wheel already exists at {target}")
        if not target.exists():
            shutil.copyfile(wheel, target)
        # uv includes this output pathname in its generated file header.
        relative = Path("outputs/generalist-wheel-stream/requirements.txt")
        (root / relative).parent.mkdir(parents=True)
        subprocess.run(
            [
                "uv",
                "export",
                "--offline",
                "--locked",
                "--no-dev",
                "--no-emit-project",
                "--format",
                "requirements-txt",
                "--output-file",
                str(relative),
            ],
            cwd=root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        if digest(root / relative) != dependencies:
            raise ValueError("Dependency lock differs from the measured install")
        lock = destination / "requirements.txt"
        shutil.copyfile(root / relative, lock)
    env = destination / "env"
    python = env / "bin/python"
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", sys.executable, str(env)], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            *mode,
            "--python",
            str(python),
            "--link-mode",
            "hardlink",
            "--require-hashes",
            "-r",
            str(lock),
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            *mode,
            "--python",
            str(python),
            "--no-deps",
            str(target),
        ],
        check=True,
    )
    # Compare installed source bytes even when uv reuses an equal-version package.
    verify = """import sys,sysconfig,zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1]) as w:
    paths=[n for n in w.namelist() if n.startswith('loopqwen/')]
    site=Path(sysconfig.get_path('purelib'))
    if any(w.read(n)!=(site/n).read_bytes() for n in paths):raise ValueError('Installed module differs')
    print(len(paths),'installed package members match the experiment wheel')
"""
    subprocess.run(
        [str(python), "-I", "-c", verify, str(target)],
        cwd=destination,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        check=True,
    )
    print(env / "bin/loopqwen")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path)
    installs = p.add_mutually_exclusive_group()
    installs.add_argument(
        "--manifest",
        type=Path,
        help="Install a comparison wheel from its pinned revision and dependency hashes.",
    )
    installs.add_argument(
        "--calculator",
        action="store_true",
        help="Install the frozen versioned calculator reader.",
    )
    installs.add_argument(
        "--aligned",
        action="store_true",
        help="Install the frozen worked-program comparison.",
    )
    p.add_argument(
        "--online",
        action="store_true",
        help="Allow fetching the pinned dependencies into an empty uv cache.",
    )
    a = p.parse_args()
    dest = a.directory or (
        Path("outputs/generalist-audio")
        if a.calculator
        else Path("outputs/generalist-exhibit-aligned")
        if a.aligned
        else DEFAULT
    )
    if a.manifest and not a.directory:
        dest = Path("outputs") / ("reader-" + read(a.manifest)["wheel"][:16])
    install(
        dest,
        offline=not a.online,
        aligned=a.aligned,
        calculator=a.calculator,
        manifest=a.manifest,
    )
