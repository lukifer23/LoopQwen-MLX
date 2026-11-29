"""Check enrolled public stems against actual fitted turns without reading benchmark labels."""

import re
from pathlib import Path
import pyarrow.parquet as pq

from loopqwen.evaluation.mechanism import unpack
from loopqwen.io import read, save, digest
from loopqwen.research.cross_view_study import tokenizer
from scripts.loopqwen_v2_common import MODELS, REPORT
from scripts.loopqwen_v2_panel import ROOT


def normalized(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def run():
    tok = tokenizer({"checkpoint": str(MODELS / "base")})
    data = Path("research/sources/loopqwen-v2/rows.json.gz")
    texts = [normalized(tok.decode(r["p"] + r["y"])) for r in unpack(data)]
    bank = "\n".join(" " + line + " " for line in texts)
    index = read(ROOT / "public-enrollment.json")
    fields = dict(
        arc_challenge="question",
        hellaswag="ctx",
        winogrande="sentence",
        openbookqa="question_stem",
        sciq="question",
    )
    result = {}
    for task, field in fields.items():
        path = Path("data/standard-five") / (task + ".parquet")
        assert digest(path) == index["upstream"][task]["sha"]
        stems = pq.read_table(path, columns=[field]).column(0).to_pylist()
        idx = index["indices"][task]
        matches = [i for i in idx if " " + normalized(stems[i]) + " " in bank]
        result[task] = dict(
            stems=len(idx),
            exact_normalized_matches=matches,
            matched_lengths_words=[len(normalized(stems[i]).split()) for i in matches],
        )
    save(
        REPORT / "public-fit-overlap.json",
        dict(
            data=digest(data),
            enrollment=digest(ROOT / "public-enrollment.json"),
            check="Entire normalized official question, sentence or HellaSwag context in any v2 fit prompt plus target; labels never loaded.",
            tasks=result,
        ),
    )
    # The sole match was a one-word stem embedded in a source-identified HotpotQA turn.
    if any(
        v["exact_normalized_matches"] != ([395] if k == "openbookqa" else [])
        for k, v in result.items()
    ):
        raise ValueError("New public stem overlap requires review")
    assert result["openbookqa"]["matched_lengths_words"] == [1]


if __name__ == "__main__":
    run()
