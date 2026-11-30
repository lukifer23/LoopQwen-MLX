# LoopQwen v2.1 on the M3 Pro

v2.1 asks whether a weight-tied recurrent body can learn an iterative computation that
carries useful state across passes, generalizes to a depth it was not trained on, and
eventually improves ordinary answers. The product comparison remains exactly two models:
the locked trained LoopQwen checkpoint and pinned untouched BF16 Qwen3.5-0.8B-Base at
ordinary depth. Depth, memory and curriculum comparisons use the same weights and stand
apart from the product estimate.

- Starting checkout `9c99191bf6a4649a7027431e5ca706c2ca2e3920`; v2 closed at `7dcb972`.
- Base `Qwen/Qwen3.5-0.8B-Base`, revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`.
- [Prospective registration](../research/diagnostics/loopqwen-v21/registration.md) ·
  [machine-readable stage state](../research/diagnostics/loopqwen-v21/state.json)
- [Store and recovery](STORE.md) · [Settled results](LOOPQWEN_V21_RESULTS.md)

## Decoder

Layers 0-3 are a frozen prelude, 4-15 one weight-tied recurrent body, and 16-23 a
frozen coda. The shared vocabulary head is frozen. Every body layer carries shared
rank-16 LoRA on its attention output projection and on `up_proj` and `down_proj`.
The attention output projection has a 2,048-wide input because of the Qwen output gate,
so the adapters hold **2,359,296** parameters. A scalar anchor gate and a training-only
557,600-parameter state readout bring the trainable total to **2,916,897**, under the
registered 6M ceiling.

Pass 0 is the ordinary path. Pass `p>=1` re-enters with

```text
h_p = h_{p-1} + sigmoid(a) * (A - h_{p-1})
```

where `A` is the frozen prelude state of the same token position and `a` starts at
0.2. K1 therefore equals Base at initialization, exactly. K1, K2, K3, K4, K6 and K8
cost 24, 36, 48, 60, 84 and 108 decoder layer visits per token. The coda reads the
actual last recurrent state.

Native qualification passed on the pinned Base: K1 logits matched with **0.0**
maximum error on three prompts; cached and incremental execution agreed within
**1.02%** relative RMS with a rejected mismatched prefix; every body adapter received
finite gradients and no prelude, coda or head tensor did; a stored generation resumed
with **0.0** weight and optimizer difference. A 32-token forward took 29.6 ms at K1
and 54.2 ms at K3; a decode step took 15.5 ms and 28.9 ms; the K3 run peaked at
1.63 GiB. K8 took 116.2 ms per forward and 61.5 ms per decode step.
[Qualification receipt](measurements/loopqwen-v21/decoder/qualification.json)

## Worlds and verifier

Three deterministic families: conditional routing, an order-dependent parts ledger and
a constrained power allocation ring. Each has a typed instance, exact intermediate
trajectory and endpoint, three training renderings, and an independently authored
natural rendering set. Splits are by world lineage.

The checked-in verifier is a Rust module compiled for `wasm32-unknown-unknown`, run by
Wasmtime 51.0.0 with 50M fuel, 64 MiB linear memory, 64 KiB input, 2 s wall time and no
guest imports. An independently written Python reference agrees on 288 gold cases and
the seeded malformed/illegal/overflow/budget suite.

```sh
% (cd verifier && cargo build --release --target wasm32-unknown-unknown)
.venv/bin/python -m scripts.loopqwen_v21_worlds differential
.venv/bin/python -m scripts.loopqwen_v21_worlds cohorts
.venv/bin/python -m scripts.loopqwen_v21_worlds replay holdout <case_id>
```

The frozen cohorts contain 3,006 training cases, 240 development cases, 720 held-out
cases at 1, 3 and 6 transitions with two renderings, 380 natural-rendering cases, and
32 routing donor-state pairs selected by gold structure. The manifest records every
file hash and the generator seed.

## Fit and evaluation

```sh
.venv/bin/python -m scripts.loopqwen_v21_fit
.venv/bin/python -m scripts.loopqwen_v21_mechanism eval --pin pins/mechanism-0.5m
```

The first milestone is 500k processed positions. The selected checkpoint is step 491
at **500,853 positions**, pinned as `pins/mechanism-0.5m`. The registered early signal
was read at the milestone; per the run direction the study stopped at 500k instead of
expanding to 1.0M. The held-out gate is scored on that pin, not on later expansion
generations. The repair child is pinned as `pins/repair-child`, manifest
`3446402536bb…`, step 119 at 120,328 positions, in lineage `repair/seed2141`.

Every update publishes a complete generation to the store. Resume validates the newest
generation, falls back to the previous verified one if needed, and records the
rollback. The fit holds the user-wide GPU lease and the existing memory, swap, peak,
disk and free-space guards.

## Store

The store is outside the checkout at
`~/Library/Application Support/LoopQwen/store-v21`; its contents, fault qualification,
leases, cleanup and backup behavior are in [the store guide](STORE.md).

```sh
.venv/bin/python -m scripts.loopqwen_store info
.venv/bin/python -m scripts.loopqwen_store verify --all
.venv/bin/python -m scripts.loopqwen_store cleanup plan
```

## Export and CLI

The standalone bundle is materialized from a stored generation and cloned from the
certified Base inventory:

```sh
.venv/bin/python -m scripts.loopqwen_v21_export mechanism/seed2141 \
  --generation 921e4d491c1f6f0d12e2100ee46f25fc38370e922364317cef7051a743750176 \
  --name mechanism-k3 --passes 3 --cli
```

The bundle keeps the pinned tokenizer, the certified Base tensors and a wheel built
from the committed checkout. `loopqwen ask --checkpoint <bundle> --tool-format qwen
--calculator` loads it through the normal public CLI.

## Repair

The permitted repair starts from the pinned checkpoint by digest in its own lineage.
It supervises the successive ledger states through the ordinary vocabulary head at
exits 1..T-1, trains on one to three transitions only, and rehearses routing, power and
ordinary replies. Its cohorts, thresholds, budget and stop rule are in
[the registered amendment](../research/diagnostics/loopqwen-v21/registration.md).

```sh
.venv/bin/python -m scripts.loopqwen_v21_repair_worlds build
.venv/bin/python -m scripts.loopqwen_v21_repair_diagnose
.venv/bin/python -m scripts.loopqwen_v21_repair_fit
.venv/bin/python -m scripts.loopqwen_v21_repair_eval
.venv/bin/python -m scripts.loopqwen_v21_repair_restore
.venv/bin/python -m scripts.loopqwen_v21_rescore
```

The repair edits `loopqwen/v21.py` (an additive patch hook) and the fitter's publication
cadence. Byte copies of the four files the step-491 manifest names as its code identity
are kept in
[historical-code](../research/diagnostics/loopqwen-v21/historical-code/README.md), and
the diagnosis reproduces twenty-four archived cases at K1 and K3 token for token before
any repair number is read.

Publication stays bounded: every eight updates plus each screen and stop boundary.

## Accounting

Mechanism fitting and diagnostics are charged to the 5-hour mechanism stage, with
interrupted attempts and pressure stops settled in
[the worker ledger](measurements/loopqwen-v21/charges). Storage, verifier and grading
are CPU work outside the native worker ledger.
