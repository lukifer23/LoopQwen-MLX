"""Collect original free generations with native Qwen rendering and real callbacks."""

import argparse
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import mlx.core as mx

from loopqwen import qwen_tools
from loopqwen.calculator_tool import tool
from loopqwen.csv_tools import tools as csv_tools
from loopqwen.evaluation.mechanism import packed, unpack
from loopqwen.identity import fingerprint
from loopqwen.io import digest, read
from loopqwen.tool_cli import open_assistant
from loopqwen.tool_session import Tool
from loopqwen.v2 import install
from scripts.loopqwen_v2_common import MODELS, REPORT, SEED, charged, parent
from scripts.loopqwen_v2_export import DEST
from scripts.loopqwen_v2_panel import ROOT


def catalog(row, root):
    if "csv" in row:
        data = row["csv"]
        path = root / data["file"]
        path.write_text(data["text"])
        return [*csv_tools([path], keyed=True), tool()]
    return [tool()] if "calc" in row else []


def load_arm(arm, split, bundle):
    if arm == "initial":
        if split != "pilot":
            raise ValueError("Initialization is for design only")
        a = parent()
        install(a._tool_model, 2, SEED)
        return a
    return open_assistant(
        SimpleNamespace(
            checkpoint=MODELS / "base" if arm == "base" else bundle, tool_format="qwen"
        )
    )


def generate(split, arm, bundle, cap, diagnose):
    suite = ROOT / (split + ".json")
    rows = read(suite)
    stage = "profile" if split == "pilot" else "dev"
    folder = REPORT / split / (arm + ("-observation" if diagnose else "")) / str(cap)
    with (
        charged(stage, f"{split}/{arm}/{cap}/obs={diagnose}") as guard,
        TemporaryDirectory() as work,
    ):
        start = monotonic()
        assistant = load_arm(arm, split, bundle)
        mx.eval(assistant._tool_model.parameters())
        load_s = monotonic() - start
        for row in rows:
            if diagnose and row["family"] not in ("tools", "documents"):
                continue
            file = folder / (row["source"] + "-" + row["variant"] + ".json.gz")
            ident = fingerprint(
                [
                    row,
                    cap,
                    arm,
                    diagnose,
                    digest(suite),
                    digest(
                        (MODELS / "base" if arm == "base" else bundle)
                        / "standalone-middle.json"
                    )
                    if arm != "initial"
                    else "v2-zero-8129",
                ]
            )
            if file.is_file():
                if unpack(file)["identity"] != ident:
                    raise ValueError("Changed frozen request")
                continue
            guard(force=True)
            callbacks = []
            providers = catalog(row, Path(work))

            def timed(provider):
                def callback(**args):
                    t = monotonic()
                    try:
                        return provider.callback(**args)
                    finally:
                        callbacks.append(
                            dict(name=provider.name, args=args, seconds=monotonic() - t)
                        )

                return Tool(
                    provider.name, provider.description, provider.parameters, callback
                )

            providers = [timed(t) for t in providers]
            session = assistant.conversation(providers)
            opening = row["question"]
            if diagnose:
                if "calc" in row:
                    from scripts.loopqwen_v2_grade import reference

                    opening += (
                        "\nVerified calculator observation: "
                        + str(reference(row["calc"]["expression"]))
                        + ". Explain how to use this result and answer directly."
                    )
                elif "csv" in row:
                    c = row["csv"]
                    data = next(
                        r
                        for r in csv.DictReader(io.StringIO(c["text"]))
                        if r[c["column"]] == c["key"]
                    )
                    opening += (
                        "\nVerified CSV row: "
                        + str(data)
                        + ". Use it to answer directly."
                    )
                else:
                    oracle = read(ROOT / (split + "-oracle.json"))
                    opening += (
                        "\nVerified facts: "
                        + oracle[row["source"] + "-" + row["variant"]]
                        + "\nUse the applicable facts to give the final decision."
                    )
            expected = assistant.tokenizer.encode(
                qwen_tools.render(
                    assistant.tokenizer,
                    [dict(role="user", content=opening)],
                    qwen_tools.declarations(providers),
                ),
                add_special_tokens=False,
            )
            prompts = [opening]
            if row.get("follow") and not diagnose:
                prompts.append(row["follow"]["question"])
            mx.reset_peak_memory()
            t = monotonic()
            outputs = []
            for prompt in prompts:
                result = session.respond(
                    prompt,
                    max_tokens=cap,
                    max_turns=4,
                    progress=guard,
                    reuse_prefix=False,
                )
                for turn in result["turns"]:
                    raw = assistant.tokenizer.decode(turn["token_ids"])
                    turn.update(
                        raw=raw,
                        closed_thinking="</think>" in raw,
                        prefill_to_first_token_s=turn["ttft_s"],
                        decode_s=turn["seconds"] - turn["ttft_s"],
                    )
                outputs.append(result)
            elapsed = monotonic() - t
            assert expected == outputs[0]["turns"][0]["prompt_ids"]
            packed(
                file,
                dict(
                    identity=ident,
                    source=row["source"],
                    variant=row["variant"],
                    family=row["family"],
                    prompts=prompts,
                    initial_prompt=fingerprint(expected),
                    seconds=elapsed,
                    load_s=load_s,
                    deadline_s=30 if row["family"] == "tools" else 12,
                    cap=cap,
                    peak=mx.get_peak_memory(),
                    outputs=outputs,
                    callbacks=callbacks,
                ),
            )
            print(
                split, arm, row["source"], row["variant"], round(elapsed, 2), flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("arm", choices=("base", "initial", "k1", "k2"))
    parser.add_argument("--bundle", type=Path, default=DEST / "screen-k2")
    parser.add_argument("--cap", type=int, default=512, choices=(512, 1024))
    parser.add_argument("--observation", action="store_true")
    a = parser.parse_args()
    generate(a.split, a.arm, a.bundle, a.cap, a.observation)
