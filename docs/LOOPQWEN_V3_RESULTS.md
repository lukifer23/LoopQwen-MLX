# LoopQwen v3 results — mechanism build and Metal qualification

**Status at this handoff: M0 qualified on Metal. M1 implemented and validated at pilot
scale. No fit, no development curve, no locked evaluation, no RSI, no product screen.**
Everything below is what was actually measured. Nothing is projected into a result.

- Registration frozen before any development score:
  [`registration.md`](../research/diagnostics/loopqwen-v3/registration.md)
- Qualification receipt:
  [`qualify/result.json`](measurements/loopqwen-v3/qualify/result.json)
- Corpus and throughput receipt:
  [`build/pilot.json`](measurements/loopqwen-v3/build/pilot.json)
- Machine and stage state:
  [`state.json`](../research/diagnostics/loopqwen-v3/state.json)

## Verdicts

| Question | Verdict | Basis |
|---|---|---|
| Does the v3 forward, loss, backward and optimizer update run on Metal? | **Yes, qualified** | M0 gate below, all checks green |
| Is the module an exact bypass of Base at initialisation? | **Yes, to the bit** | 3/3 prompts, logit max abs difference 0.0000 |
| Does a real gradient reach the recurrent transition? | **Yes** | field path, 4 of 4 transition tensors non-zero |
| Does the endpoint loss reach the recurrent path once the bridge moves? | **Yes** | after 12 updates, `delta_out` 1.216e-3 |
| Are the frozen Base weights preserved? | **Yes** | parameter digest identical before and after |
| Is checkpoint and optimizer restore exact? | **Yes** | all 18 tensors and full AdamW state equal |
| Is there a substantive fit? | **No** | no fit was run |
| Depth extrapolation, causal use of state, carry-only continuation? | **Unmeasured** | no checkpoint to evaluate |
| Language delivery and broad product quality? | **Unmeasured** | no checkpoint to evaluate |
| Matched-time RSI? | **Not unlocked** | mechanism gate not attempted |

A Metal availability check, a dummy matmul and a system-wide utilisation figure were
explicitly not treated as qualification. The gate drives the real fit entry point.

## M0 — what the Metal hot path actually did

One K3 ledger batch, four rows, 915 positions, through `loopqwen.v3.fit.Engine`, the
same object the fit uses. Device `Device(gpu, 0)` asserted in the process and again in a
fresh interpreter.

| Check | Result |
|---|---|
| Trainable parameters | **2,804,736** of a 3,000,000 ceiling |
| Loss, finite | **4.7275** |
| — endpoint cross entropy | 3.5783 |
| — typed field loss | 2.2985 |
| — preservation penalty | 0.0000 (bridge still exactly zero) |
| Tensors changed by one AdamW update | **18 of 18** |
| Largest parameter change | 3.003e-4 |
| Step wall time | 0.118 s (1.916 s with capture attached) |
| Peak MLX allocation | 3.06 GiB |
| Base bypass, module off | 3/3 identical token ids, logit difference 0.0 |
| Base bypass, module on, zero bridge | 3/3 identical token ids, logit difference **0.0** |
| Cached vs uncached logits | max abs difference **0.0** |
| Frozen Base parameter digest | unchanged, `ffb3572f…` |
| Base weight file digest | unchanged |
| Optimizer save → restore | exact parameters and exact AdamW state, step 13 |
| Metal capture | started, **3,631,475,120 bytes**, GPU device occupancy 89% |

### Where the gradient goes

The bridge starts at exactly zero, so at initialisation the endpoint loss cannot reach the
recurrent module — that is arithmetic, not a bug. Both halves of the requirement are
measured:

| Path | `delta_out` | `gate_out` | `context` | `q` | `readout_in` | `bridge_in` |
|---|---:|---:|---:|---:|---:|---:|
| Field loss at zero bridge | 2.425e-3 | 5.033e-4 | 2.104e-3 | 5.075e-4 | 2.366e-2 | 0 |
| Endpoint loss at zero bridge | **0** | **0** | **0** | — | — | 0 |
| Endpoint loss after 12 updates | **1.216e-3** | **1.631e-3** | **4.930e-4** | — | — | 3.401e-2 |

The endpoint loss also fell from 3.5783 to 3.0781 across those twelve updates while the
bridge was unblocked, which is the delivery check rather than a claim about accuracy.

### Two defects the gate caught

Both would have silently produced a plausible-looking run:

1. **The context projection was never applied.** `transition` computed the pooled
   attention context and concatenated it directly, so `self.context` was a dead
   196,608-parameter tensor and the recurrent path's gradient through it was exactly zero.
   The `context` column above is now non-zero because the projection is applied.
2. **Transition counters were registered as a module.** A `dict` attribute on an MLX
   module is treated as a submodule, so `counters` appeared in `trainable_parameters()`
   and would have been written into the weight file. Counters are now a plain object with
   `__slots__`.

## M1 — corpus, feature cache and the committed schedule

Implemented and exercised end to end at pilot scale: 120 lineages per family rather than
the registered 2,000. **The full-scale build was not run.**

| Pilot cohort | Items | Structural groups |
|---|---:|---:|
| train | 270 | 168 |
| dev | 60 | — |
| locked | 310 | — |
| holdout | 60 | — |
| Training/evaluation group overlap | **0** | required by the registration |

Feature cache: 270 items, 48,075 total positions, 44,405 evidence positions, 3,670 target
positions, 196.9 MB, extracted in 17.1 s. Peak allocation 2.76 GiB.

Measured throughput, batch 4, homogeneous in (family, transition depth), after warm-up:

| Bucket | Steps/s | Positions/s |
|---|---:|---:|
| routing K1 | 15.5 | 6,671 |
| routing K2 | 13.5 | 7,901 |
| routing K3 | 13.5 | 8,489 |
| ledger K1 | 8.0 | 6,690 |
| ledger K2 | 7.3 | 6,455 |
| ledger K3 | 6.2 | **5,641** |

The schedule was committed from this measurement alone, before any development score
existed: milestones **25K, 100K, 250K** positions, and the 250K point projects to
**44.3 s** of GPU time at the slowest bucket. That headroom is real and is why the
registration does not need a fallback milestone. It also means the dominant cost of this
study is evaluation and generation, not the fit.

The rich corpus is also verified: routing prompts average 138 tokens and ledger prompts
191, ledger answers average 24 tokens, and the prompt/answer token boundary is an exact
prefix on every item checked.

## Native cost

| Stage | Charged | Budget | Used |
|---|---:|---:|---:|
| profile | **188.0 s** | 900 s | 20.9% |
| mechanism | 0 s | 7,200 s | 0% |
| rsi | 0 s | 7,200 s | 0% |
| product | 0 s | 7,200 s | 0% |
| verify | 0 s | 1,800 s | 0% |
| restore | 0 s | 900 s | 0% |

Ten attempts are on the ledger, eight of them the same qualification job retried after a
specific fix. Each retry was charged, including the ones that ended `stopped` on a defect.
The lease was free and no worker was live at handoff.

## What is not claimed

- No accuracy number of any kind exists for v3. There is no fitted checkpoint.
- The pilot corpus is not the registered corpus; the 2,000-lineage-per-family build has
  not been produced.
- The two families are verified by dual independent references and a 16-test suite, but
  they have never been scored against a model.
- Three of the eight published-v3 claims — depth extrapolation, causal use of carried
  state, carry-only continuation — remain unmeasured, not negative.
- Natural delivery and broad product quality remain unmeasured, not negative.

## Repository test state

`python -m pytest tests -q`: **306 passed, 10 skipped, 1 failed**. The single failure is
`tests/test_phase7.py::test_exact_parent_and_resumed_cursor`, which raises
`Incompatible parent implementation or assets` from
`loopqwen/training/exposure.py:62`. It reproduces identically with all v3 work stashed and
is a dependency-version drift in an archived phase-7 parent fingerprint, not a v3
regression. It was left alone: the archived parent is historical evidence and re-blessing
its fingerprint is a separate decision.
