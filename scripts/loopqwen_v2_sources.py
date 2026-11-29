"""Recover the hashed upstream inputs used by the frozen cohort compilers."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from shutil import copyfileobj
from urllib.request import urlopen

from loopqwen.io import read, digest
from scripts.dialogue_state_material import BASE as SGD
from scripts.program_language_material import DOLLY_SHA, DOLLY_REV
from scripts.program_reasoning_material import GSM_REV
from scripts.report_calculation_material import FIN, TAB
from scripts.table_question_panel import URL as WIKISQL

DATA = Path("data/research_external")
ROOT = Path("research/diagnostics/loopqwen-v2")


def run():
    hashes = read(ROOT / "sealed-manifest.json")["upstream_sha256"]
    hashes["dolly/original.jsonl"] = DOLLY_SHA
    hashes["drop_dataset.zip"] = read(ROOT / "secondary-hashes.json")["dataset_sha256"][
        str(DATA / "drop_dataset.zip")
    ]
    urls = {
        "dolly/original.jsonl": f"https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/{DOLLY_REV}/databricks-dolly-15k.jsonl",
        "strategyqa/strategyqa_dataset.zip": "https://storage.googleapis.com/ai2i/strategyqa/data/strategyqa_dataset.zip",
        "gsm-test-official.jsonl": f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REV}/grade_school_math/data/test.jsonl",
        "coqa/coqa-dev-v1.0.json": "https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-dev-v1.0.json?source=coqa",
        "tabmwp-test.json": f"https://raw.githubusercontent.com/lupantech/PromptPG/{TAB}/data/tabmwp/problems_test.json",
        "wikisql/source.tar.bz2": WIKISQL,
        "drop_dataset.zip": "https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip",
    }
    for name in hashes:
        if name.startswith("sgd/"):
            urls[name] = SGD + name.removeprefix("sgd/")
        if name.startswith("folio/"):
            urls[name] = (
                "https://raw.githubusercontent.com/Yale-LILY/FOLIO/5d7bb84c7edab3fb358e057d2807f19cf5cf5e2d/data/v0.0/"
                + Path(name).name
            )
        if name.startswith("finqa/"):
            urls[name] = (
                f"https://raw.githubusercontent.com/czyssrs/FinQA/{FIN}/dataset/"
                + Path(name).name
            )
    assert set(urls) == set(hashes)
    for name, url in urls.items():
        p = DATA / name
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=p.parent, delete=False) as file:
                temp = Path(file.name)
                try:
                    with urlopen(url, timeout=120) as stream:
                        copyfileobj(stream, file)
                    file.flush()
                    if digest(temp) != hashes[name]:
                        raise ValueError(f"Unexpected upstream bytes for {name}")
                    temp.rename(p)
                finally:
                    temp.unlink(missing_ok=True)
        if digest(p) != hashes[name]:
            raise ValueError(f"Existing file differs: {name}")
    print(f"Verified {len(urls)} upstream inputs.")


if __name__ == "__main__":
    run()
