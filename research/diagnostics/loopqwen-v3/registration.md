# LoopQwen v3 registration

**Written before the first development score exists.** Everything below is frozen.
Deviations are recorded as deviations, not silently absorbed.

- Checkout at registration: `f56c8ea5` plus the M0 commit that introduced
  `loopqwen/v3/`.
- Base: `Qwen/Qwen3.5-0.8B-Base`, revision
  `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, certified release
  `exports/standalone-middle-576/base`, frozen BF16, inventory
  `e296d289a70a1dbe4de592fda55d6c650e7de46fcb2b38aa110b6199d7d15a3f`.
- Seeds: fit/generation `3101`, decision rule `31027`.

## Mechanism

One new module, `loopqwen/v3/module.py::RecurrentState`, **2,804,736** trainable
parameters (ceiling 3,000,000). Eight 128-wide slots. The Qwen decoder and the
tied vocabulary head are frozen; every tensor under `model.text` is excluded from
the optimizer and its digest is asserted unchanged at the end of each run.

Episode:

1. One ordinary causal Qwen prefill of the prompt produces a **read-only evidence
   bank** (post-final-norm states at prompt positions). The bank is derived from
   prompt tokens only and is asserted never to contain answer tokens, gold state or
   verifier output.
2. The slots start from a pooled read of the bank and then run the **same learned
   transition** K times. Each step queries the bank and applies a gated residual
   update. The slots are the only mutable input carried between steps.
3. Token generation is conditioned on the final slots through a **zero-initialised
   residual bridge** immediately before the frozen head. The final slots are fixed
   for the whole answer.
4. Re-entry on a genuinely new user or tool turn re-runs the prefill and restarts
   the episode. `module_off` is an exact short-circuit to untouched Base.

The bridge output starts at exactly zero, so at initialisation the module is a
byte-exact bypass of Base. This is verified, not assumed.

## Families

Two families, both integer-only, both with two independent reference
implementations (`worlds.execute` and `worlds.execute_alt`) that must agree on
every instance or generation refuses it.

**Conditional routing.** Labelled conditional graph; structural templates
`chain`, `hub`, `mesh`, `ring`; 2-4 distractor edges; changed starts; permuted
evidence order; 1-6 moves. Endpoint is a station label.

**Multi-item ledger.** Three parts with quantity and unit price. Line operations:
receive, ship, customer return, transfer, reprice, line discount. Total-level
operations: percentage discount and percentage fee, folded onto the running total
**in the order written** and floored to whole dollars. Templates `flat`,
`discount`, `transfer`. The endpoint is every line plus the total, so a
constant-prediction strategy cannot pass.

Order dependence is load-bearing and asserted in `tests/test_loopqwen_v3.py`.

## Splits

A split unit is a structural group, never a seed.

- routing group = a three-round Weisfeiler-Lehman hash of the graph, excluding the
  start node, so a changed-start pair can never straddle a cohort.
- ledger group = template plus the ordered operation-kind program, so an
  original/edited pair can never straddle a cohort.
- reordered renderings and relabellings inherit their group.

Templates held out of fitting entirely: routing `ring`, ledger `discount`.

| Cohort | Contents |
|---|---|
| `train` | 2,000 lineages per family, transitions 1-3, group bucket 0-69 |
| `dev` | 240 per family, transitions 1-3, group bucket 70-81 |
| `locked` | 300 per family at 3 transitions and 300 at 6, bucket 82-99 |
| `holdout` | 150 per family, only the held-out template, 3 transitions |
| `locked-pair` | 60 ledger original/edited pairs at 3 transitions |
| `locked-natural` | 75 per family, held-out wording |
| `locked-carry` | 75 per family, carry-only continuation |

Four- and six-transition instances never enter the fit. Achieved overlap between
the training pool and every evaluation cohort must be **0 structural groups**; the
`corpus.manuscript` receipt records it and fails the build if it is not zero.

## Fit

- Depths 1, 2 and 3, real rollout at K = the instance's transition count.
- Loss: endpoint cross entropy through the frozen head + 0.5 × typed field loss at
  each transition + 0.02 × bridge-residual L2 on ordinary prompts.
- AdamW, learning rate 3e-4, weight decay 0.01, bias correction on, batch 4
  homogeneous in (family, transitions).
- Milestones: **25K** positions (engineering), **100K** (development depth curve
  and complete ledger pairs), **250K** (first research decision). Milestones are
  pinned before they are evaluated.
- If measured throughput makes 250K infeasible, the largest viable milestone is
  frozen **from the initial timings, before any development score is read**, and
  the evidence limit is stated.

## Gates

Primary cohort = `locked` at the stated depth, in-distribution templates, complete
answers graded by exact match on the formatted `FINAL:` line. Intervals are paired
bootstrap at the source-lineage level, 95%, 10,000 resamples.

**Promotion (all required).**

1. Three-transition K3 ≥ 70% pooled, ≥ +10 points over K1 in **both** routing and
   ledger, pooled paired lower bound > 0.
2. Unseen six-transition K6 ≥ 50% pooled, ≥ +10 points over K3, positive pooled
   paired lower bound, positive point estimates in both families.
3. ≥ 25% complete ledger-pair success at the selected depth, positive same-weight
   depth effect on that paired endpoint.
4. Matched-compute reset loses accuracy with a positive paired lower bound for
   retained state.
5. Targeted state swap produces the predicted directional effect against
   unpatched, same-state, wrong-slot and perturbation-size-matched noise controls.
6. Carry-only continuation: reported whether or not it passes. A state-sufficiency
   claim requires beating reset with a positive paired lower bound **and** reaching
   ≥ 60% absolute on that cohort.
7. Natural complete answers show a positive higher-depth gain with supported wins
   in both families, and ordinary preservation loses no more than 5 points.

**Stop rules.** A failed prerequisite closes downstream jobs. A run that ends
before 100K positions may document feasibility and software behaviour and cannot
close the scientific hypothesis. Repeated failure after one specific fix closes
that job and leaves independent work running.

## Pivot (M4)

At most one, only on a measured miss, only after a targeted development read.

- slots cannot encode first-step fields → split global and per-entity state in the
  existing slots and add explicit field supervision;
- early states correct, K6 repeats or loses them → add an operation pointer or an
  explicit progress field and train one-, two- and three-step continuations;
- structured answers pass, natural delivery misses → keep the transition frozen
  and repair only the bridge.

Base, data budget and success bars stay fixed. K4/K6 stay outside the fit. Any
pivot must fit inside the eight charged worker-hours total.

## RSI (M5)

Static and adaptive recurrent children from one weights and optimizer generation,
two rounds maximum. Adaptive mix frozen at 50% learnable failures or improving
strata, 30% rehearsal, 20% exploration. Equal trained positions **and** equal total
wall time, with diagnosis, proposal, verification and selection charged in the
adaptive arm's clock. A win needs ≥ +5 points and a positive paired lower bound
against equal-time static training, plus retention on ordinary and easy cases, and
replication on a fresh curriculum seed.

## Product (M6)

Standalone MLX export, loaded and run from an empty environment outside the
checkout. Frozen screen against untouched Base on fresh knowledge, reasoning,
chat, grounded documents, executable tools and structured output: reasoning mode,
512-token cap, fixed prompts, fixed scoring, fixed deadlines. Preserve the broad
target for a powered sealed comparison: public parity lower bound above −2 points,
≥ +10 absolute macro points, ≥ 60% absolute success, ≥ +15% relative macro lift,
with breadth across chat, tools and at least one reasoning or document family.

## Native budget

One GPU worker. `profile` 900 s, `mechanism` 7200 s, `rsi` 7200 s, `product`
7200 s, `verify` 1800 s, `restore` 900 s. Hard ceiling 28,800 charged seconds.
The pivot is funded from unspent stages, never added on top. Every attempt is
reconciled against the same charge ledger under
`docs/measurements/loopqwen-v3/charges/`.

## Explicitly out of scope

Reclassification, deletion, quarantine and historical re-verification are not
performed. `lineages/qualification/faults-1795985797245/latest` is left damaged,
because the damage is the evidence.

---

## Amendment A1 — written after the engineering milestone, before any development score

Recorded at the point where no generation has been scored by any v3 checkpoint. What
the 25K engineering run measured (no evaluation): 32 updates, 25,808 positions in
3.4 s on Metal (7,566 positions/s, host data loading 4% of step time), loss finite.
Everything below was fixed before a development score existed.

**A1.1 Corrected corpus (replaces the pilot corpus the registration described).**
Five identities are kept separate: `lineage` (case: world plus full program, the
registered bootstrap unit), `world`, `group` (structural split unit, never replaced by
a pair id), `pair`, `effective` (hash of the prompt text the model sees). Row ids are
unique or the build refuses. The no-op ledger reorder is gone; ledger presentation
siblings use the compact rendering and routing siblings must differ in effective
prompt. Edited ledger pairs are 60 pairs (120 rows), same group, answers verified
different by both independent references. Panels (`locked-depth3`, `-depth6`, `-pair`,
`-natural`, `-carry`) are drawn from disjoint cases; every audit failure aborts the
build. Counts: train 5,700 rows (4,500 full episodes of 4,000 lineages, 1,200 split
episodes), dev 560, locked 1,620, holdout 600; group overlap with the fit is 0 for
every evaluation split. The three-transition locked ledger panel has 23 structural
groups for 300 rows; the group-aware analysis below is therefore reported next to
every registered lineage interval.

**A1.2 Natural and carry panels.** `locked-natural` is a free-answer prompt that asks
for no output format, graded by a semantic grader that reads the stated facts (it
passes any wording that states the right final facts and fails a wrong or
contradictory one). The earlier strict-format wording variant is dropped from the
gates. `locked-carry` is a true interrupted episode: a prefix episode runs K_p
transitions and the 8x128 slot state is serialised; the suffix episode has its own
prefill containing only the remaining operations (routing suffix repeats the rule
text; ledger suffix repeats the part roster) and *no* prefix text, prefix features,
KV or oracle fields. Each carry case has a donor prefix differing in exactly one
consequential fact with identical suffix tokens and a reference-verified different
answer.

**A1.3 Carry training mix.** A state-sufficiency claim is untestable if the module
never saw a resumed episode, so about one third of fit batches are split episodes
(prefix K_p in {1,2}, suffix K_s in {1,2}, total <= 3). Four-, and six-transition
compositions and every locked case remain outside the fit. Loss is unchanged.

**A1.4 Frozen analysis.** `scripts/loopqwen_v3_analysis.py`: registered
source-lineage paired bootstrap (10,000, seed 31027, 95% percentile), plus a
structural-group cluster bootstrap and, for pairs, resampling by pair id. Promotion
needs gates 1-5 and 7 as registered; the strongest claim wording also needs the
group-aware interval to agree. Gate 5 is operationalised as: targeted-slot swap moves
the generated answer to the donor's reference answer more often than same-state,
wrong-slot and magnitude-matched-noise controls, each with a positive paired lower
bound. Ordinary preservation: a 40-item ordinary panel, module-on K=3 versus
untouched Base, may lose at most 5 points. Whole-model comparisons are against
untouched Base at ordinary depth, same prompt token ids, same greedy policy (40 new
tokens exact, 60 natural, 24 ordinary — the longest gold answer in the pool is 26 tokens — stop
on newline / blank line / EOS).

**A1.5 Throughput.** The registered milestones (25K, 100K, 250K) stand. Measured
throughput makes 250K about 330 updates, 0.22 of a pass over the 1.1M-position pool,
which is cheap to run and may be under-trained; no reduction is needed. Contingent
continuation pins are fixed now: 1M, 2.5M, 5M positions. Rule: evaluate the development
panel at 100K and at every later pin; the locked panel is read exactly once, at the
first pin P >= 250K where the development pooled K3 accuracy gained less than 3 points
over the previous pin, or at 5M, or when charged mechanism seconds reach 4,200,
whichever comes first. If P is 250K it is the registered decision; otherwise the read
at P is reported as an A1 decision and the earlier development reads stay in the
record. No locked item is scored for checkpoint selection.

**A1.6 Pivot funding.** Unchanged: at most one pivot, funded from unspent mechanism
seconds, with its prediction, controls and a fresh confirmation split registered before
it is fit.

---

## Amendment A2 — pivot P1, written before the pivot is fit

**Evidence that triggers it (development reads, original module, A1 ladder).**

| positions | dev K1 pooled | dev K3 pooled | routing K3 | ledger K3 | typed fields |
|---:|---:|---:|---:|---:|---|
| 100K | 8.6% | 9.1% | 21.2% | 0% | routing ~chance, ledger 0% |
| 250K | 17.1% | 17.6% | 41.2% | 0% | routing ~chance, ledger 0% |
| 1M | 14.4% | 14.4% | 33.8% | 0% | routing ~chance (7.5-15%), ledger 0% |

K1 and K3 are identical at 1M, typed fields are wrong at step one, and ledger generations
repeat the first part. The earliest failed link is step-one state encoding: the original
module mean-pools the prompt into the initial slots and reads the bank with one global
query. This matches the registered pivot "slots cannot encode first-step fields". The
original run and gates stay in the record. The A1 2.5M segment was running at this point
and is reported as a ladder pin, not used for selection.

**Pivot P1 (the one funded pivot).** `SlotState`: each slot reads the evidence bank with
its own learned query at initialisation and at every transition (entity-local memory);
the transition remains one shared set of weights applied identically at every step;
slots mix only through a mean summary. Slot-wise typed readout (slot 0 node, slots 0-2
stock and price, slot 3 total, slot 4 progress = transitions completed). Added
supervision: the *initial* state is supervised against the instance's starting fields,
and progress is supervised at every step. Optimisation changed as part of the package
(learning rate 1e-3, gradient clip 1.0, batch 8; same AdamW weight decay, same data,
same carry mix); the result is attributable to the package, not to any one part. Base,
the corpus, the bridge (zero-initialised), the data budget and every gate are unchanged.

**Prediction (distinguishing).** At 1M positions, on the development panel, typed
step-one field accuracy is >= 80% for routing and >= 50% for the full ledger vector
(three stocks, three prices, total), initial-state accuracy is >= 90% routing and
>= 70% ledger, and dev pooled K3 exceeds K1 by >= 5 points. The original module's
step-one accuracy was ~12% routing and 0% ledger. Missing the step-one prediction
at the 5M pin closes P1 as a negative result and no further architecture is funded.

**Controls.** Same-checkpoint K1 vs K3, reset, base, and the carry conditions of A1; the
original-module 1M checkpoint as the comparison arm; frozen-Base bypass at
initialisation (exact).

**Fresh confirmation split.** If P1 passes its development prediction, the registered
locked panels (disjoint from every development read) are scored once at the stop pin
under the A1.5 rule; in addition a second locked corpus is generated with seed 3102
(new cases, same group rule, never scored before) and is the replication read.

**Ladder and cost.** Pins 100K, 250K, 1M, 2.5M, 5M, development read at each, same
policy. Mechanism seconds are funded from the unspent stage; the original mechanism
spend (about 1,000 s at this point) is counted.

**A1.5 plateau rule, clarification (recorded after the 100K read).** The "<3 point
gain" stop applies only once dev K3 pooled >= 30%; below that the ladder continues,
because a floor-level model has not plateaued, it has not started.

---

## Proposed Amendment A3 — NOT FUNDED, NOT STARTED

Written after the P1 closure so the idea is on record before any evidence for it exists.
Nothing here is registered until the owner approves and a probe result is recorded.

1. **Probe (diagnostic, no fit).** On a few hundred frozen-Base prefills, decode the start
   node (routing) and starting stock/price of each part (ledger) with one identical small
   readout from (a) final-norm states and (b) a middle-layer state. Prediction: (b) beats (a)
   by at least 20 points on both families. A null result closes the evidence-bank hypothesis
   and the v3 line.
2. **If funded: P2** swaps the evidence bank to the middle layer (cache rebuild about 6 min),
   keeping `SlotState`, the corpus, the gates and the budget; prediction and closing pin as
   in A2 (initial-state >= 90%/70% and step-one >= 80%/50% at 1M, closing at 5M), with the
   seed-3102 locked corpus as the fresh confirmation. The registered one-pivot limit is
   already spent, so P2 needs explicit owner approval.
