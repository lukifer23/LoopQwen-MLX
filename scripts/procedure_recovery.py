"""Read-only verification and accounting for the pilot and the retained predecessors."""

from pathlib import Path
from loopqwen.io import read, save, digest
from loopqwen.store import Store
from scripts.procedure_attempts import OUT
from scripts.procedure_fit import STORE, RELEASE


def main():
    stores = (
        STORE,
        Path("checkpoints/paired-successor/store"),
        Path("checkpoints/routing-successor/store"),
    )
    result = {}
    for path in stores:
        if not path.is_dir():
            raise FileNotFoundError(path)
        store = Store(root=path)
        lineages = [
            str(p.relative_to(path / "refs/lineages").parent)
            for p in sorted((path / "refs/lineages").rglob("latest.json"))
        ]
        result[str(path)] = {}
        for line in lineages:
            gs = store.generations(line)
            items = []
            for g in gs:
                check = store.verify(g["manifest"])
                if not check["ok"]:
                    raise ValueError((line, g, check))
                items.append(dict(step=g["step"], manifest=g["manifest"]))
            result[str(path)][line] = items
    releases = {}
    for p in RELEASE.glob("*.safetensors"):
        sha = digest(p)
        if sha != read(p.with_suffix(".json"))["sha256"]:
            raise ValueError(p)
        releases[p.name] = dict(sha256=sha, bytes=p.stat().st_size)
    charges = [read(p) for p in sorted((OUT / "charges").glob("*.json"))]
    save(
        OUT / "recovery.json",
        dict(
            stores=result,
            releases=releases,
            settled_worker_seconds=sum(
                x["seconds"] for x in charges if x["status"] != "running"
            ),
            failed_jobs=[x["job"] for x in charges if x["status"] == "stopped"],
            active=[x["job"] for x in charges if x["status"] == "running"],
        ),
    )


if __name__ == "__main__":
    main()
