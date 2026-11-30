# LoopQwen v3 diagnostic (lineage d1): where is performance lost?

> Follow-up: [hidden-history memory lineage m1](LOOPQWEN_V3_MEMORY.md). The ledger step-one arithmetic failure below did not recur there (99% exact total at step one). m1 changed data volume (60,000 episodes per depth versus 2,200), MLP size, 1,000-class total and subtotal heads, a continuous value encoding, subtotal supervision and state noise together, so which change mattered is untested; data volume is the leading candidate and tests carried hidden state directly.

**Question.** With a frozen Qwen front end, can a small shared learned transition reliably
compose new operations and carry a useful state across a context boundary, and where is
performance lost between reading the prompt, updating state and saying the answer?

**Answer in one paragraph.** Reading is not the main loss: the routing start node is blindly
readable from both Qwen banks (95.7% final, 98.8% mid) and the ledger facts are readable from the
mid bank (98.6% full vector) and from the final bank when addressed (95.6%). The
transition is where the loss is, and it splits by family. **Routing:** a plain shared MLP
transition fits 1-3 steps perfectly and then drifts (36.7% complete state at six steps); a
contractive repair (LayerNorm on the state plus training-time state noise) fixes it:
**98.7% complete state at six steps on 300 fresh cases in 300 groups, 98-100% at 7-8 steps,
retained-state advantage +75.0 points (lower bound +70.0), and a genuine counterfactual
handoff** (restore 100% own, swap moves 100% to the donor, reset 43%). **Ledger:** the
transition cannot compute the exact total after even one operation (41% at step one for every
operation kind) although stock and price are ~100%; noise, normalisation, digit heads and
supplying the starting total did not fix it. The integrated text-to-answer candidate was
**not earned and not built**: the locked execution criterion failed for ledger and the probe
tested only the start node, not edges or operations.

## Corrections to the earlier record (from raw receipts)

- The original module's best development pin (250K) scored **33/187 against untouched Base
  31/187 (15 wins, 13 losses)**: indistinguishable from Base. At 1M it was 27/187 (5 wins,
  9 losses). P1 at 5M: 2/187 (1 win, 30 losses); K1 and K3 text were identical on 187/187 and
  K3 hit the 40-token cap on 185.
- Archived ledger "typed field accuracy" was a seven-way all-or-nothing score, and the
  original module has no archived initial-state score.
- **The earlier conclusion that "this bank cannot support entity extraction" is withdrawn.**
  A blind readout reads the routing start node from the final bank at 95.7%, yet P1 reached
  12%. The earlier modules fed the raw bank unstandardised, with end-to-end training from a
  mean-pooled or query read. The loss was in that module and its training, not in the facts'
  availability for routing. For ledger the final bank does fail blind access (67.6% per field,
  4.9% full vector) while aligned access succeeds, so ledger facts exist there but are hard to
  address blindly, and the mid bank fixes that. Whether feature standardisation alone would
  have rescued P1 was **not tested**.
- **Stopping-procedure deviation.** A1.5 said the locked panel is read once at the plateau pin;
  the ladder was stopped on development evidence and A1.5 was clarified after the 100K read.
  The original locked panels stay **unread**.

## 1. Fact accessibility (A4.2, frozen before running)

Fresh set `d1-probe`: 160 routing and 160 ledger worlds, structural groups and effective
prompts disjoint from every earlier panel; compact / work order / held-out `chatty` wording,
reordered evidence, matched single-fact edits. Held-out = 30% of groups (all wordings).
Same standardisation, readout (width 64, 500 Adam steps), seeds and cases for every cell.
Final-tap parity with the production forward: max abs 0.5-0.75 in bf16 (batched padding).

Held-out mean per-field accuracy (full vector in brackets):

| Cell | Routing node | Ledger 3 stocks + 3 prices |
|---|---:|---:|
| final, blind | 95.7% (95.7) | 67.6% (4.9) |
| final, aligned (analyst) | 99.7% | 99.2% (95.6) |
| mid, blind | 98.8% (98.8) | **99.8% (98.6)** |
| mid, aligned (analyst) | 99.7% | 100% |
| literal token, blind | 28.0% | 40.6% |
| literal token, aligned | 100% | 100% |
| shuffle final blind / aligned | 11.9 / 12.8% | 21.7 / 23.1% |
| majority | 10.3% | 21.2% |

Mid minus final, blind: routing **+3.0** [+0.9, +5.5] (below the +20 bar); ledger **+32.1**
[+29.7, +34.5] (large effect). Complete matched-edit pair, derived initial total and
held-wording splits are in `measurements/loopqwen-v3/diag/probe/d1/`. No floor or ceiling
blocked the contrasts that matter (controls at chance; the ledger blind-final cell sits mid-range),
so no fresh threshold was needed. A null here would have applied to these readouts and banks only.
**Decision-table result:** branch (a) for ledger (bank-only mid substitution would be a clean
fit), and for routing the bank is not the bottleneck. Aligned and literal cells are analyst
controls, never model inputs.

## 2. Clean-interface execution (A4.3, criterion locked before fitting)

Typed verified start state and typed operations; one shared transition; the model's own state
vector is the only state carried; references create labels and score. Trained on 1-3 steps
with per-step supervision, evaluated on unseen six-step programs (and 7-8 step stress).

| | Routing step 1 | Routing six-step | Ledger step 1 | Ledger six-step |
|---|---:|---:|---:|---:|
| A4 baseline, test | 100% | **36.7%** | **34.3%** | 7.7% |
| A5 repaired, fresh cases | 100% | **98.7%** | 41.2% (baseline config) | 10.8% |

Routing baseline complete state by step: 1.00 1.00 .997 .947 .75 .33 (exact to the training
depth, drift beyond it; the identity control is 0-30%). Repaired (`LayerNorm` out + state noise
sigma 0.3, chosen on 120 separate development cases from a frozen five-config grid:
27.5% baseline, 81.7% noise 0.3, 97.5% LN+noise 0.3): **1.00 1.00 .997 .987 .993 .987**; reset
control 7-36%; stress 7 steps 98-100%, 8 steps 98-100%; later-query cases (rules first used after
the boundary) 98.7%; operation-order permutations 96.6% (n=29, small). Repaired routing meets
the locked criterion: step one >= 80%, six-step >= 50%, retained-state advantage positive
(+75.0 [+70.0, +79.7], 300 cases, 300 groups).

Ledger: stock and price ~100% at step one, **exact total 41%** (MAE 0.77), for every first
operation kind (receive 46%, ship 38%, transfer 54%, line discount 43%, reprice 43%; stock and
price 98-100%). The frozen grid (digit head, noise 0.1/0.3, LayerNorm) was no better on development
(six-step 7.5% baseline vs 1.7-5.8%); a post-hoc exploratory run that also supplies the
verified starting total (development only) stayed at ~36% step one. Training ledgers contain no
total-level percentage operations (the `discount` template is held out), so the failing link is exact
product-sum arithmetic by a small MLP, not memory, drift or operation type. Retained-state
advantage is positive (+10.8, lower bound +7.1) but the accuracy bars fail.

## 3. Counterfactual handoff (A4.4)

Prefix of three operations, state serialised to float32 bytes, new episode with **only the
bytes and the suffix** (no prefix operations, typed start state, features, KV or oracle fields);
donor prefix differs in one consequential fact; identical suffix; reference-verified different
outcome; whole outcome scored against own and donor.

| Condition | Routing own / donor / changed-field follows donor (n=44, 44 groups) | Ledger own / donor / follows donor (n=100, 97 groups) |
|---|---|---|
| restore | **100** / 0 / 0 | 14 / 0 / 3.5 |
| reset (zero state) | 43 / 46 / 46 | 0 / 0 / 5.5 |
| same-state | 100 / 0 / 0 | 14 / 0 / 3.5 |
| swap | 0 / **100** / **100** | 1 / 7 / **43.9** |
| partial (top-2 dev slots) | 95.5 / 4.5 / 4.5 | 4 / 0 / 7.8 |
| partial (bottom-2) | 97.7 / 2.3 / 2.3 | 4 / 1 / 7.5 |
| noise matched to the partial displacement | 100 / 0 / 0 | 9 / 0 / 3.9 |

Routing: restore beats reset by +56.8 points (lower bound +40.9) and reaches 100% absolute, so
the **state-sufficiency bars pass in the clean typed arm**, and swap flips the outcome to the donor
on every case. Ledger: the swap moves the donor-differing fields toward the donor 43.9%
of the time against ~4% for controls, so the carried state does hold the changed content, but
restore is only 14% because the downstream arithmetic fails. **Single-slot mapping found no
signal:** development gains per slot were 0, the state is distributed (LayerNorm), so the partial
interventions are near-null controls rather than a localisation result. Routing handoff
cases are limited by edit validity (the suffix carries the graph, so only start/early-move edits
that keep the suffix legal qualify); n=44. The inspectable worked example (fields at every
step, own versus swapped) is in `handoff.worked_example` of the summary: boundary after
step 3; restore predicts nodes 7,2,7,2,7,1 (= gold), the swapped suffix predicts 7,2,7
(= the donor's continuation).

## 4. What the result changes, and what it does not

- **Changes:** (1) the recurrent-state idea is not dead; a shared transition composes unseen
  longer routing programs and survives a context boundary when its state is made contractive,
  so "carried state cannot compose" is refuted in the clean arm. (2) The earlier negative was
  the module and its training, not fact access (for routing). (3) For ledger, state update
  arithmetic is the blocker; a bigger reader will not fix it.
- **Does not show:** anything about text input. Typed edge tables and operations were given. The
  probe tested only start node and starting stock/price, not edges, operations or the rule
  text the transition needs; the integrated reader and bridge were therefore not earned and
  were not built, and no natural-language or Base comparison was run. Routing
  repair was selected on development cases among five configs and read once on fresh groups; ledger
  has no passing arm.
- **Next question that deserves GPU:** the ledger arithmetic bottleneck (exact product-sum;
  e.g. a structured or digit-wise multiply module) and a probe of edge-table and operation
  readability from the banks. **Neither follow-on (equal-time adaptive curriculum, sealed
  broad comparison against Base) deserves GPU time**: there is no integrated mechanism pass.

## Cost, restore, storage

Charged since this task began: **1,016 s** of the 3,600 s authorised (diagnosis 624 s through the
A4 runs, ~392 s follow-through including two aborted runs of mine); mechanism 3,933 s of
7,200; all native attempts 4,468 s of 28,800. One GPU lease throughout; device asserted
`Device(gpu, 0)` in every worker. Pinned BF16 Base untouched; historical cleanup untouched.
These diagnostics need no checkpoint beyond receipts (tiny models trained in seconds);
per-case values and predictions are in `measurements/loopqwen-v3/diag/{probe,exec,repair}/`.

```sh
.venv/bin/python -m scripts.loopqwen_v3_probe --tag d1                       # A4.2
.venv/bin/python -m scripts.loopqwen_v3_exec --tag d1                         # A4.3/A4.4
.venv/bin/python -m scripts.loopqwen_v3_repair --tag d1 --families routing    # A5
.venv/bin/python -m scripts.loopqwen_v3_repair --tag d1-ledger --families ledger
.venv/bin/python -m scripts.loopqwen_v3_repair --tag d1-ledger --exploratory  # post-hoc, dev only
.venv/bin/python -m scripts.loopqwen_v3_opbreakdown
```

Honest process notes: two probe runs and one repair run were lost to my own bugs (a
host-memory swap guard stop, a rename that broke two function signatures, a ledger set sized
past the available groups); all were charged and fixed at the cause. The ledger repair run
used a fresh set of 240 cases and 213 groups; its `d1` summary file contains only routing.
