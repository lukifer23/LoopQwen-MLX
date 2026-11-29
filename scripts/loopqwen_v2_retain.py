"""Archive or restore the measured v2 generation, optimizer and teacher target states."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from loopqwen.io import digest, read, save
from scripts.loopqwen_v2_common import REPORT, RUN

ARCHIVE = Path("research/results/loopqwen-v2")


def files(branch):
    fit = read(REPORT / (branch + "-fit.json"))
    checkpoint = Path(fit["checkpoint"])
    pointer = checkpoint.parent / "latest.json"
    state = read(checkpoint / "state.json")
    if (
        read(pointer) != fit["state"]
        or digest(checkpoint / "state.json") != fit["state"]["state"]
    ):
        raise ValueError("Unexpected terminal generation")
    if any(digest(checkpoint / name) != sha for name, sha in state["hashes"].items()):
        raise ValueError("Invalid generation")
    teacher = RUN / "teacher" / (fit["identity"]["data"] + ".safetensors")
    if digest(teacher) != fit["identity"]["teacher"]:
        raise ValueError("Different teacher")
    paths = [pointer, *sorted(checkpoint.iterdir()), teacher]
    previous = read(pointer)["previous"]
    if previous is not None:
        prior = checkpoint.parent / previous
        state = read(prior / "state.json")
        if state["identity"] != fit["identity"] or any(
            digest(prior / name) != sha for name, sha in state["hashes"].items()
        ):
            raise ValueError("Previous optimizer generation differs")
        paths.extend(sorted(prior.iterdir()))
    return paths


def retain(branch):
    paths = files(branch)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    path = ARCHIVE / (branch + ".zip")
    request = {str(p.relative_to(RUN)): digest(p) for p in paths}
    with TemporaryDirectory(dir=ARCHIVE) as tmp:
        build = Path(tmp) / path.name
        with ZipFile(build, "w") as z:
            for p in paths:
                name = str(p.relative_to(RUN))
                z.writestr(ZipInfo(name), p.read_bytes(), compress_type=ZIP_DEFLATED)
        if path.exists():
            if digest(path) != digest(build):
                raise ValueError("Existing archive differs")
        else:
            build.rename(path)
    save(
        ARCHIVE / (branch + ".json"),
        dict(
            branch=branch,
            archive=digest(path),
            bytes=path.stat().st_size,
            members=request,
            fit=digest(REPORT / (branch + "-fit.json")),
        ),
    )


def restore(branch, dest):
    src = ARCHIVE / (branch + ".zip")
    proof = read(ARCHIVE / (branch + ".json"))
    if digest(src) != proof["archive"] or proof["fit"] != digest(
        REPORT / (branch + "-fit.json")
    ):
        raise ValueError("Wrong archive or fit receipt")
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(src) as z, TemporaryDirectory(dir=dest) as tmp:
        if set(z.namelist()) != set(proof["members"]):
            raise ValueError("Changed file list")
        for name, sha in proof["members"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(name)
            tmpfile = Path(tmp) / name
            tmpfile.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as inp, tmpfile.open("wb") as out:
                shutil.copyfileobj(inp, out)
            if digest(tmpfile) != sha:
                raise ValueError(name)
            target = dest / name
            if target.exists() and digest(target) != sha:
                raise FileExistsError(target)
        # Publish the verified pointer last, after all generation members.
        for name in sorted(proof["members"], key=lambda n: n.endswith("/latest.json")):
            target = dest / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / name).rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("retain", "restore"))
    p.add_argument("branch")
    p.add_argument("--destination", type=Path, default=RUN)
    a = p.parse_args()
    if a.action == "retain":
        retain(a.branch)
    else:
        restore(a.branch, a.destination)
