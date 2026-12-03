"""Measure the four-billion-parameter practical reader with its direct template."""

from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_material import OUT, ROOT

ARM = "strong-q4"
TRAINED = "preference-12031-2048-q8"


def run():
    folder = OUT / "practical-direct"
    invoke, grade = commands(
        Path("outputs/generalist-practical-direct"), folder / "commands.json"
    )
    grade(ARM, "native-direct")
    relations = {}
    for first, other, policy in (
        (ARM, "base", "native-direct"),
        (ARM, TRAINED, "native-direct"),
        (TRAINED, ARM, "native-direct"),
        (ARM, ARM, "thinking"),
    ):
        args = ["--control-protocol", policy] if policy != "native-direct" else []
        invoke(
            "compare",
            first,
            "development",
            "--protocol",
            "native-direct",
            "--control",
            other,
            *args,
        )
        name = first if other == "base" else first + "-vs-" + other
        if args:
            name += "-vs-" + policy
        f = OUT / "comparison/development/native-direct" / (name + ".json")
        r = read(f)
        p = r["primary"]
        if sum(x["n"] for x in p["families"].values()) != 224:
            raise ValueError("Incomplete practical comparison")
        relations[name] = {
            "sha256": digest(f),
            "materially_better": p["macro_gain"] >= 0.05
            and p["interval"][0] > 0
            and min(v["gain"] for v in p["families"].values()) >= -0.03
            and r["screen"]["interval"][0] > 0
            and r["service"]["relative_time"] <= 0.8,
            "exact_gain": p["macro_gain"],
            "interval": p["interval"],
            "time_ratio": r["service"]["relative_time"],
        }
    invoke("coqa", ARM, "--protocol", "native-direct")
    save(
        folder / "result.json",
        {"design": digest(ROOT / "strong-direct.md"), "relations": relations},
    )
    print(relations, flush=True)


if __name__ == "__main__":
    run()
