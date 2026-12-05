"""Reproduce the installed O'Reilly disagreement by changing only the native batch shape."""

import time

import mlx.core as mx
from mlx_lm.generate import batch_generate

from loopqwen.generalist_calculator import deliver
from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_calculator_data import REQUESTS
from scripts.generalist_calculator_results import rows_for
from scripts.generalist_evaluate import load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import OUT
from scripts.middle_depth_budget import worker


def run():
    arm = ACTORS[0]
    public = {r["id"]: r for r in read(REQUESTS)}
    receipt = FOLDER / "installed" / (arm + ".json")
    installed = {
        r["id"]: r["reply"] for r in read(receipt)["results"]["ORLY"]["answers"]
    }
    batches = [
        (p, b)
        for p, b in rows_for(arm, "calculator-exhibits")
        if installed.keys() & {r["id"] for r in b["rows"]}
    ]
    results = {}
    with worker(
        "eval",
        "rehearsal-exhibit-batch-shape",
        root=OUT,
        budgets=BUDGET,
        group_budget=("generalist-rehearsal-demo", 90),
    ) as guard:
        model, tok, sha, bits, _ = load_arm(arm)
        tok.eos_token_ids = [248044, 248046]

        def generate(group):
            guard()
            prompts = [public[r["id"]]["prompt_ids"] for r in group]
            if any(
                prompt_ids(tok, public[r["id"]]["prompt"], False) != ids
                for r, ids in zip(group, prompts, strict=True)
            ):
                raise ValueError("Different tokens for installed and archived source")
            mx.synchronize()
            start = time.monotonic()
            gen = batch_generate(
                model,
                tok,
                prompts,
                max_tokens=[192] * len(prompts),
                return_token_ids=True,
                prefill_batch_size=min(4, len(prompts)),
                completion_batch_size=len(prompts),
                prefill_step_size=192,
            )
            mx.synchronize()
            return gen.token_ids, time.monotonic() - start

        for path, batch in batches:
            group = batch["rows"]
            if len(group) != 8 or batch["identity"]["model"] != sha or bits != 8:
                raise ValueError("Different width, release or precision")
            wide, wide_s = generate(group)
            for row, packed in zip(group, wide, strict=True):
                key = row["id"]
                if key not in installed:
                    continue
                (single,), seconds = generate([row])
                single_text = tok.decode(single)
                packed_text = tok.decode(packed)
                result = deliver(
                    single_text.partition("</think>")[2].strip(),
                    finished=len(single) < 192,
                )
                difference = next(
                    (i for i, (a, b) in enumerate(zip(packed, single)) if a != b),
                    min(len(single), len(packed))
                    if len(single) != len(packed)
                    else None,
                )
                results[key] = {
                    "archive": digest(path),
                    "release": sha,
                    "width_eight_ids": packed,
                    "width_one_ids": single,
                    "archived_tokens_reproduced": packed == row["ids"],
                    "installed_text_reproduced": single_text == installed[key]["text"],
                    "installed_answer_reproduced": result["answer"]
                    == installed[key]["answer"],
                    "first_different_token": difference,
                    "width_eight_text": packed_text,
                    "width_one_text": single_text,
                    "width_eight_batch_seconds": wide_s,
                    "width_one_seconds": seconds,
                }
        if results.keys() != installed.keys():
            raise ValueError("Missing installed fork")
    save(
        FOLDER / "installed-batch-check.json",
        {"source": digest(REQUESTS), "installed": digest(receipt), "rows": results},
    )
    print(
        [
            (
                k,
                v["first_different_token"],
                v["archived_tokens_reproduced"],
                v["installed_text_reproduced"],
            )
            for k, v in results.items()
        ]
    )


if __name__ == "__main__":
    run()
