"""Check that the carried-state patch hook really replaces the state.

Loads the parent checkpoint, takes the first frozen routing pair, and reports the
relative distance between recipient, donor and noise states together with the effect
of the same patch on the second exit. This separates "the patch does not move the
answer" from "the patch is not applied".
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx

from loopqwen.io import save
from scripts.loopqwen_v21_common import REPORT
from scripts.loopqwen_v21_repair_diagnose import (
    PARENT,
    common_mask,
    intervention_prompt,
    load_gz,
    load_model,
    patch_all,
    patch_mask,
)

OUT = REPORT / "repair"
DATA = Path("research/sources/loopqwen-v21/repair")


def rel(a, b):
    return float(mx.linalg.norm(a - b) / mx.linalg.norm(a))


def main():
    model, tok, _dir, state = load_model(PARENT)
    pairs = load_gz(DATA / "repair-pairs.json.gz")
    pair = pairs[0]
    recipient = tok.encode(intervention_prompt(tok, pair["recipient"]), add_special_tokens=False)
    donor = tok.encode(intervention_prompt(tok, pair["donor"]), add_special_tokens=False)
    _a, donor_states = model.pass_states(mx.array([donor]), 1)
    _b, recipient_states = model.pass_states(mx.array([recipient]), 1)
    donor_state = donor_states[0]
    recipient_state = recipient_states[0]
    noise = mx.random.normal(donor_state.shape)
    noise = (noise / mx.linalg.norm(noise) * mx.linalg.norm(donor_state)).astype(donor_state.dtype)

    # Identity check: a zero patch must change the second exit.
    zero_delta = None
    _c, unpatched = model.pass_states(mx.array([recipient]), 2)
    _d, zeroed = model.pass_states(
        mx.array([recipient]), 2,
        patch=lambda h, physical: mx.zeros_like(h) if physical == 0 else h,
    )
    zero_delta = rel(unpatched[1], zeroed[1])

    _e, swapped = model.pass_states(
        mx.array([recipient]), 2, patch=patch_all(donor_state, "post")
    )
    _f, noisy = model.pass_states(
        mx.array([recipient]), 2, patch=patch_all(noise, "post")
    )
    _g, masked = model.pass_states(
        mx.array([recipient]), 2,
        patch=patch_mask(common_mask(recipient, donor, len(recipient)), donor_state, "post"),
    )

    receipt = {
        "generation": PARENT,
        "step": state.get("step"),
        "pair_id": pair["pair_id"],
        "prompt_tokens": {"recipient": len(recipient), "donor": len(donor)},
        "state_distance": {
            "donor_vs_recipient": rel(recipient_state, donor_state),
            "noise_vs_recipient": rel(recipient_state, noise),
        },
        "second_exit_effect": {
            "zero_patch": zero_delta,
            "donor_full": rel(unpatched[1], swapped[1]),
            "noise_full": rel(unpatched[1], noisy[1]),
            "donor_common_span": rel(unpatched[1], masked[1]),
        },
        "patch_applied": zero_delta > 0.01 and rel(unpatched[1], swapped[1]) > 0.0,
        "max_abs_difference": float(mx.abs(unpatched[1] - swapped[1]).max()),
    }
    save(OUT / "patch-check.json", receipt)
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
