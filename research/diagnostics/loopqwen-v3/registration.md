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

---

## Amendment A4 — fresh diagnostic lineage `d1` (frozen before any `d1` result exists)

Owner-authorised follow-up: one bounded experiment in a fresh lineage. v3 and P1 conclusions
and all original locked panels are unchanged and unread by this lineage. A3's proposed
probe is superseded by, and folded into, this amendment.

### A4.0 Corrections to the record (from raw receipts)

- At its best development pin (250K) the original module scored **33/187** against untouched
  Base **31/187** (15 wins, 13 losses); at 1M, 27/187 (5 wins, 9 losses). That is
  indistinguishable from Base, not evidence of a working module. P1 at 5M: 2/187 (1 win, 30
  losses); K1 and K3 text were **identical on 187/187** and K3 hit the 40-token cap on 185.
- Ledger "typed field accuracy" in the archived dev analysis is a seven-way all-or-nothing
  score; it hides per-field and total-MAE behaviour. The original module has no archived
  initial-state score (only P1 recorded one). New diagnostics report per field and per step.
- **Stopping-procedure deviation.** A1.5 said the locked panel is read once at the plateau pin.
  The ladder was stopped on development evidence (K1 = K3, fields at chance) and A1.5 was
  clarified after the 100K read; the original 2.5M pin was fit but never evaluated, and P1
  was closed at its registered 5M pin. The original locked panels remain **unread**.

### A4.1 Sets

`probe` (seed `d1-probe`): 160 routing and 160 ledger worlds from structural groups present
in no earlier panel, each rendered as compact, work order and held-out `chatty` wording, a
reordered-evidence variant, and a matched single-fact edit of every one of those (exactly one
of: start node, one stock, one price). Rows carry gold character spans for the start node,
three starting stocks and three starting prices. Effective prompts are disjoint from every
earlier panel; the build fails otherwise. Fitting rows are work-order, compact and reordered
rows of the 70% training groups; held-out = the 30% test groups, all wordings. `chatty` is
never fit. `exec` (seed `d1-exec`): typed worlds; training programs of 1-3 steps; evaluation
programs of 6 steps and a stress slice of 7-8 steps, from structural groups disjoint from the
training groups.

### A4.2 Fact accessibility

Taps on identical token ids: `final` (post-final-norm, 24 blocks) and `mid` (residual after
block 12, preselected, never tuned). Same per-dimension standardisation from training tokens,
same readout (projection to 64, small MLP head per field type), same Adam budget (500 steps,
batch 64, lr 2e-3) for every cell. Modes: `blind` (per-field learned query over the whole
bank), `aligned` (mean over the gold span; analyst control only, never available to a model),
`literal` (token ids only, blind and aligned). Controls: majority class, label-shuffle on
the final tap (blind and aligned). Facts: start node; three stocks; three prices. The initial
total is computed on the host from the *extracted* stocks and prices and reported separately
(exact and MAE). Reported: per-field accuracy, full-vector accuracy, complete matched-edit
pairs, train versus held-out, by wording; cluster bootstrap over structural groups (2,000
resamples, seed 31027). Large middle-layer effect: mid-blind minus final-blind mean per-field
held-out accuracy >= +20 points with group-bootstrap lower bound > 0 (A3's bar). "Facts
accessible": a cell reaches >= 80% mean per-field held-out accuracy and exceeds its shuffle
control by >= 30 points. If a cell sits at floor (<= majority + 10) or ceiling (>= 95%) for
every tap, the test cannot separate the taps there; the finding is then stated as such and
any new threshold is frozen on a fresh seed (`d1-probe-b`) before it is run.
Decision table: (a) blind-mid large effect and >= 80% -> bank-only substitution is the clean
next fit; (b) blind fails on both taps, aligned-final >= 80% -> build a reader with explicit
token/span addressing; (c) aligned fails on both taps but literal succeeds -> add a
token-identity channel; (d) blind-final >= 80% -> the bank is not the bottleneck. A null
applies to these readouts and banks only.

### A4.3 Clean-interface execution

One compact shared transition. Input: a verified *typed* starting state (embedded) and typed
ordered operations (plus, for routing, the typed edge table). The independent references
create labels and score outputs; they never apply a transition. The model's own updated state
is the only state input to the next step; typed readouts exist for supervision and scoring.
Trained on 1-3 steps with intermediate supervision; evaluated on unseen 6-step programs and
7-8 step stress, with operation-order permutations and later-query subsets (items/rules never
mentioned in the prefix). Controls: identity/copy, reset (the same trained transition, state
restarted from the typed start each step: comparable work, no retention), reference as
sanity ceiling. **Locked development pass criterion (continuation):** step-one routing node
accuracy >= 80% and step-one full ledger state (all seven fields) >= 50%; a positive paired
retained-state advantage (normal minus reset, six-step complete-state accuracy, group
bootstrap lower bound > 0); and >= 50% pooled complete-state accuracy at six steps. Both
families reported. Training: segments of 1,500 steps up to 6,000 (batch 64); stop at the first
segment end where the criterion holds on separate development cases or after 6,000 steps; the
test cases are scored once.

### A4.4 Counterfactual handoff (clean arm)

100 six-step cases per family, split after step 3, with a donor prefix differing in one
consequential fact/operation, identical suffix, reference-verified different final state.
The model's state after the prefix is serialised to bytes (float32); the resumed episode
receives only that state and the suffix (no prefix operations, typed start, features, KV or
oracle fields). Conditions: restore, reset (zero state), same-state, swap, partial-slot swap
and size-matched noise. Slot mapping is chosen on separate development cases; noise is matched
to the *actual* partial intervention's displacement. Reported: own and donor full-state
scores, fields that differ between own and donor outcomes follow the donor, fields that agree
are preserved, per-field. One worked example is saved with fields at every step.
State-sufficiency bars unchanged: restore beats reset with positive paired lower bound and
>= 60% absolute.

### A4.5 Follow-through and budget

At most one integrated follow-through, chosen from the A4.2 decision table and the A4.3
result, funded only by an evidence-backed branch: 900 s additional diagnosis, 2,700 s
follow-through, inside the inherited 7,200 s mechanism and 28,800 s overall ceilings (3,452 s
charged at start). If clean-state execution fails, the remainder is spent on the transition
failure or the experiment closes. A candidate through the ordinary Qwen head must report
teacher-forced answer and termination loss, free-generation completeness and cap hits,
directed answer movement under swaps, with a supervised explicit termination token and
token-boundary parity; typed or gold-aligned arms stay labelled; the natural grader is fixed to
reject contradictory answers before any natural panel is used. Evaluation resumes bind
checkpoint, corpus and policy so a reused tag cannot mix arms.

---

## Amendment A5 — follow-through chosen from the A4 results (frozen before it runs)

**A4 results that choose it (test6 read once, development cases separate).** Probe: routing
start node is blindly readable from both taps (final 95.7%, mid 98.8%; mid-final +3.0, below
the +20 bar); ledger blind full-vector access fails on the final bank (4.9% full, 67.6% per
field) and works on the mid bank (98.6% full, 99.8% per field; mid-final +32.1 per field,
group-bootstrap lower bound +29.7: large effect, decision-table branch (a)); aligned-final
reads 99.2%/95.6%, shuffle and majority controls at chance. Clean execution (typed start and
ops, 6,000 steps, loss ~0 on training depths) **misses the locked criterion**: routing step
one 100%, six-step complete state 36.7% (<50%; collapse after step 5, a perfect fit that
drifts beyond depth 3), retained-state advantage +13.3 points (lower bound +6.3); ledger step
one 34% (<50%; exact total is the bottleneck, MAE 0.8), six-step 7.7%, advantage +7.7
(lower bound +4.9). Handoff: ledger restore 5% own, swap moves donor-differing fields to the
donor 43% (state carries content, arithmetic fails); routing handoff had only 11 valid cases.

**Decision (per the A4 rules): clean execution failed, so no reader and no bridge are built.**
The remaining budget goes to the transition failure with one bundled, ablated repair.
Grid (fixed): routing {baseline, state-noise sigma 0.1, 0.3, LayerNorm-out + 0.1, LayerNorm-out
+ 0.3}; ledger {baseline, digit-wise total head, digits + noise 0.1, digits + noise 0.3,
digits + LayerNorm-out + 0.1}. State-noise: Gaussian noise of std sigma times the state RMS
added to the model's own state before each training step (a contractive-dynamics
regulariser; no noise at evaluation). Digit head: the exact total is classified as three
base-10 digits (clipped to 999) instead of regressed. 4,500 steps, batch 64, same data and
depths (1-3) as A4. **Selection rule:** highest development six-step complete-state accuracy
on 120 separate development cases (ties: the simpler config); selection never sees the test.
**Final read:** the selected config once on fresh cases (seed `d1-exec-b`, 300 six-step and
100 each of 7 and 8 steps, groups disjoint from training and from every earlier panel) and a
larger handoff pool. Same locked criterion as A4.3, reported with the baseline on the same
fresh cases. Budget: at most 2,700 s, charged. If the repaired transition still misses the
criterion, the experiment closes with the earliest failed link stated.

### A5 outcome (appended after the run; the frozen text above is unchanged)

Routing: dev six-step 27.5% (baseline), 29.2% (noise 0.1), 81.7% (noise 0.3), 57.5% (LN + noise
0.1), 97.5% (LN + noise 0.3); selected LN + noise 0.3 by the frozen rule; fresh cases
(`d1-exec-b`, 300 cases, 300 groups): six-step complete state 98.7% (baseline 33%), step
one 100%, advantage +75.0 [+70.0, +79.7] vs baseline +5.3 [-2.0, +12.3]; locked criterion met.
Ledger: no grid config beat the baseline on development (7.5% six-step; others 1.7-5.8%);
fresh cases (240, 213 groups) baseline step one 41.2%, six-step 10.8%; criterion not met.
Post-hoc exploratory (development only): supplying the starting total left step one ~36%; per-operation
step-one exact total 38-54%. Handoff and per-case records are under `docs/measurements/loopqwen-v3/diag/`.
The ledger fresh set was sized to 240 because the six-step ledger group space is small once earlier panels are
banned. Cost: 1,016 s of the 3,600 s authorised.

---

## Amendment A6 — lineage `m1`: hidden-history memory (frozen before any model touches the panel)

Owner-authorised bounded follow-up in a fresh lineage; closed v3, P1 and every original locked
panel are untouched. **Question:** can a compact learned recurrent state preserve information a
later operation needs when the current *visible* state shows it nowhere?

**Fixture (reproduced with both independent references before anything else).** One bolt at
$2, other lines empty; prefix A adds a persistent 10% total discount, prefix B 20%; both leave
stocks [1,0,0], prices [2,3,2] and a $1 visible total; the identical suffix receives two bolts:
totals $5 and $4 (`execute` and `execute_alt` agree). The old carry generator rejected
identical displayed states and excluded the `discount` template, the only one with total-level
operations.

**Frozen panel** (`scripts/loopqwen_v3_memory.py build`, digest `9c6e601c4cb9e6844ecde7e582165848649e9b0548dac3c09e9887dc0b09a1e6`, summary
`docs/measurements/loopqwen-v3/memory/panel-summary.json`): pair = two cases with the same
suffix operations, query and roster whose prefixes differ by one edit; edits balanced across
`pct` (percentage changed), `kind` (discount vs fee) and `order` (swapped order of two total
operations). Panels: **hp3** 150 pairs (prefix 1-2 operations, depth 3, 24 groups: the group space of
three-operation hidden-policy programs is small), **hp6** 200 pairs (prefix 3 + suffix 3, unseen
length, 188 groups), controls **vis** 100 (visibly different prefix state, different answer),
**noeffect** 100 (identical visible state, different prefix, queried answer identical: query is
stock of line 0), **unseen** 100 (hidden-policy pairs with a 15% discount or fee, a percentage in no
fitting case), **relabel** 100 (hp3 pairs with item lines permuted), **six** 300 single six-operation
cases for the complete-state bar; dev: 100 hp3 and 100 hp6 pairs from separate groups. Train
and dev use all primitive operations and every template on 1-3 operations with the 760 panel
groups excluded; six-operation compositions never enter the fit. Every rendition (typed and
two wordings) states the persistence rule; the suffix signature (suffix operations, query,
roster) and the suffix text are asserted identical within every pair; the model receives no
group, pair or lineage id. Each pair has an independent-reference-verified different answer
(same answer for `noeffect`).

**Executor.** One compact shared transition over a fixed-size serialised state (8 slots x 48 floats).
Typed starting facts and typed operations (kind, item, target, a continuous value encoding so an
unseen percentage is representable) are allowed; the references create labels, legal cases and
grading and never apply a transition. All state exchanged between operations and across the
handoff is the model's own update. The state carries an explicit *pending policy queue*: six
slots read out as (none/discount/fee, percentage) and supervised at every step, plus supervised
subtotal and total heads (1,000-class) and stock and price heads. No prefix tokens, KV, cached
prefix features, gold intermediate state or replay of hidden history reach suffix execution.

**Conditions** (suffix transition count fixed across them): *normal* rollout; *snapshot-only*
(answer decoded from the boundary state without the suffix; a deterministic visible-snapshot
arm has zero both-correct by construction); *boundary reset* (boundary state replaced by a fresh
encoding of the visible stocks and prices, then the normal suffix); *per-step reset*;
*exact roundtrip* (float32 bytes); *bidirectional swap* (A's suffix with B's boundary state and the
reverse; identical suffixes make the donor's answer the directional target); same-state;
magnitude-matched noise; depth (full suffix versus only its first operation). Invariant fields
under a swap (stocks, prices) are logged. Exact references are the upper control; several worked
pairs with intermediate states are saved.

**Decision rules.** *Memory claim:* on hp3 AND (as the extrapolation claim) on hp6 -
complete-pair success (both queried answers correct) >= 60%; group-paired 95% bootstrap lower
bound (10,000 draws over groups, seed 31027) of normal minus boundary-reset complete-pair
success > 0; directional swap correct >= 60% in each direction. Controls reported: vis, noeffect
(swap must leave the answer unchanged), unseen (separately: new rule versus composing known
ones), relabel. *Advance to an integrated language claim only if* the memory claim holds, depth
benefit is positive (paired lower bound > 0), and complete-state accuracy on the six-operation cases
is >= 50%. **Stopping procedure:** fit in segments of 4,000 steps up to 24,000; stop early when
development hp3 complete-pair success >= 60% at a segment end; otherwise run to the cap, locate the
first failing operation (per-operation step-one exactness and per-field error) and make at most ONE
focused repair, refit once, then close. The test panels are scored once per arm.
**Budget:** 900 s diagnosis plus 2,700 s follow-through, bounded in practice by the 3,267 s left of the
7,200 s mechanism ceiling at the start (3,933 s charged); all attempts charged. The integrated
language arm (frozen Qwen reader, bridge, termination target, Base comparisons) is conditional on the
advance rule above and is otherwise not run.

### A6 outcome (appended; the frozen text above is unchanged)

Both arms hit the 24,000-step cap. Arm B (the single repair: 20,000 floor-sensitive tiny-subtotal episodes per
depth in half of every batch) on the test panels: hp3 24.7% complete pairs (arm A 11.3%), group-paired
normal-minus-boundary-reset +24.7 [lower bound +17.5], directional swaps 51.3 / 44.0%; hp6 1.5%;
six-operation complete state 20.7%. Memory claim: not earned (60% / 60% bars missed); advance to language:
no. Boundary reset, per-step reset and snapshot-only score 0% on hp3; policy pair distinguished 100%.
Cost 397 s. Details: docs/LOOPQWEN_V3_MEMORY.md.

---

## Amendment A7 — lineage `n1`: Qwen3.5-0.8B's native recurrent state (frozen before any n1 measurement)

**Why.** Eight of the nine prior v3 lineages bolted a new module onto a frozen Qwen and tested it on
typed synthetic worlds. Qwen3.5-0.8B-Base is a hybrid: 18 of 24 layers are Gated DeltaNet (GDN) layers
that carry a fixed-size recurrent state, the other 6 are full attention with a KV cache. The model already
has a compact learned state. This lineage studies *that* on text, with no new parameters until the training
stage. Owner-approved budget for this lineage (the answer "yes, let's do it" to a proposal of 6 + 6 GPU-hours):
**measurement stage <= 21,600 charged seconds, training stage <= 21,600**, charged in its own ledger
(`docs/measurements/loopqwen-n1/charges/`), one GPU worker, native MLX, Base pinned BF16 and never modified.
This replaces the 28,800 s overall ceiling for this lineage only; v3 ceilings and all closed panels stand.

**Tasks (text, fresh worlds with groups disjoint from every earlier panel).** Conditional routing. A
few-shot preamble E of three fixed complete example episodes (distinct worlds) demonstrates the format; it is
part of every arm's context. Episodes: *prefix* (rules, start station, first j moves, "hand over"), *suffix* (the
remaining moves and the question; variant **rep** repeats the rules, so only the *current station* must be carried
and it is stated nowhere in the prefix text; variant **norep** omits the rules, so graph and station must be
carried). Answers are `FINAL: <station>` scored exactly. Token ids for a handed-off episode are the concatenation
of separately encoded prefix and suffix ids in every arm (token-boundary parity).

**M1 latent serial depth.** Single-prompt routing, 1-8 moves, 120 fresh cases each: (a) answer-only after the
few-shot preamble, (b) the same with a written trace (`Trace: F -> D -> A`) before the answer. Reports accuracy by moves
with group-bootstrap intervals. The gap between (a) and (b) is the measured value of explicit serial computation.
**M2 layer-by-depth decodability.** For prefixes of j = 1..5 moves (600 fresh worlds each, held-out groups for
testing) the residual stream after each of the 24 blocks at the last prefix token is read by a linear probe for the
*current station letter* (a fact that must be computed, never copied), and for the start station (copied) as a contrast.
Standardised features, 300 Adam steps, label-shuffle and majority controls, group bootstrap. Output: a layer x j
heatmap; "computed in the forward pass" means held-out accuracy >= 50% at some layer; the layer at which accuracy
first exceeds 50% as j grows is the measured depth cost per move.
**M3 native-cache handoff and causal patching.** Pairs whose prefixes differ in one early fact (start or an early
move), identical suffix, verified different answers (independent references). The caches after E+prefix are
serialised: per GDN layer (conv state, recurrent state) and per full-attention layer (K, V). A pair is *valid* if both
members are answered correctly with the full own cache (so state is sufficient in principle). On valid pairs, with the
suffix fed as new tokens only (no prefix tokens): **full** (own cache), **donor-full**, **gdn-only** (own GDN states, KV
of E only), **gdn-donor** (donor GDN states, KV of E only), **kv-only** (own KV, GDN state of E only), **kv-donor**,
**none** (KV and GDN of E only = suffix-only Base), noise matched to the donor displacement, and a sweep replacing the
GDN states of one group of three GDN layers at a time by the donor's. Metrics: own-correct rate, donor-follow rate.
Bars: sanity: donor-full follows >= 80%. **Native compact state carries the fact** if gdn-only is correct >= 50% and
gdn-donor follows >= 50% on valid pairs with the none arm near the 1/stations floor; attention carries it if kv-donor
follows >= 50%. Group-paired bootstrap (10,000, seed 31027) for gdn-donor minus none follow and kv-donor minus none
follow. Valid-pair count is reported; if fewer than 30, the moves-per-prefix is reduced using M1 before any claim.
**Decision.** (i) gdn-only carries: next lineage stage tests norep and the ledger pairs, then training extends the
carry. (ii) only full/KV carry: the training stage fits LoRA so the fixed-size GDN state alone carries the fact
(the registered A8 will fix its objective, ablations and bars before any training). (iii) full-history Base fails
valid-pair screening even at 2 moves: switch to the trace arm and report. The training stage is not funded by this
amendment beyond its ceiling; it needs its own frozen amendment.

### A7 measurement outcome (appended; frozen text above unchanged)

M1 (latent serial depth, routing, 120 cases per move count): answer-only accuracy 81, 51, 44, 33, 25, 27, 31, 21% for 1-8 moves;
with a written trace 88, 87, 72, 67, 53, 53, 33, 34%. M2/M2b (layer-by-depth probes, held-out groups): the copied start
station is ~100% decodable at every layer; the *current* station (computed, not copied) is never decodable at the boundary or
at the end of the moves sentence (<= 40% at any layer, j = 1-4), while the final answer at the answer position becomes
decodable from about layer 15 (best layer 79, 67, 50, 34% for 1-4 moves, tracking M1). M3 on routing: only 3 of 200
two-move pairs were valid (both members correct with the full cache); with the full cache Base is no better than with no history
(member accuracy 38% vs 42%): Base does not use the prefix in this format (A7 decision branch iii). M3b, the associative-recall
version (exact 4-digit code, N = 3/6/12/24 entities, 59-60 valid pairs each): **full cache 100%, attention KV alone 93-100% (donor
follow 93-100%), fixed-size GDN state alone 0% at every N (per-digit match 10% = chance, outputs parse at 100%), every GDN layer group
0%, donor GDN swap 0%.** The shuffled-displacement control is also at chance. Cost 3,268 s of the 21,600 s measurement ceiling.

## Amendment A8 — training the native GDN state to carry (frozen before training)

**Question.** Can LoRA fine-tuning make Qwen3.5-0.8B's own fixed-size GDN state carry an exact fact across a context boundary
when the KV cache of the prefix is dropped, a capability the base model lacks (0%)? **Objective.** For a recall episode (prefix
listing N units with 4-digit codes; suffix asking one unit's code) run the prefix, keep only the 18 GDN layers' (conv, recurrent)
states, give the suffix an *empty* KV cache, and minimise answer-token cross entropy; gradient flows through the carried GDN
states into the prefix computation. No exemplars (format is learned), no replay of prefix tokens, no oracle. LoRA rank 16 on
every attention, GDN (in_proj_qkv, out_proj) and MLP projection; AdamW lr 3e-4, micro-batch 1 x 4 accumulation, up to 3,000 updates,
N sampled from {3, 6, 12}. Base weights are never modified (adapters only; adapters-off equals Base exactly, checked).
**Controls.** (a) the same recipe with answers shuffled across examples (must stay near chance); (b) Base with LoRA off; (c) the
full-cache and KV-only conditions of the same fine-tuned model; (d) a donor-GDN swap on pairs. **Evaluation** on fresh worlds
(60 pairs per N), generation through the ordinary head, greedy: GDN-only exact-code accuracy and donor-follow at N = 3, 6, 12 (seen)
and 24, 48 (unseen sizes), capacity curve, and a distractor-filler variant (0, 64, 256 filler tokens between prefix and
suffix). **Bars.** State carries the fact: GDN-only accuracy >= 80% and donor-follow >= 80% at N = 6, >= 50% at N = 24 (unseen size);
shuffle control <= 5%; full-cache accuracy of the tuned model within 5 points of Base; 40-item ordinary QA accuracy within 5
points of Base. **Stop rule.** Evaluate at 600, 1,200, 2,400 and 3,000 updates; stop at the first checkpoint that clears the
bars or at the cap. If GDN-only stays under 20% at the cap, the result is "this recipe cannot make the native state carry" and the
lineage closes the carry question. Budget: at most 7,200 charged seconds of the training stage for this experiment.

### A8 attempt 1 and the single repair A8.1 (recorded before the repaired run)

Attempt 1 (A8 as frozen: lr 3e-4, full recall mix from step 1) **failed by optimisation collapse, not by the scientific
criterion**: loss stayed at chance (1.52; four random digits over six answer tokens) through 600 updates, and the tuned model's
full-cache recall fell to 0% and ordinary QA from 46% to 2%, so the stop rule's "GDN-only < 20%" is uninformative about whether
the capability is learnable. Pipeline checks passed (adapters-off logits identical to Base, training-mode GDN path matches the
inference path within bf16, full-cache loss 0.33 and carry loss 2.66 at initialisation, gradients reach all 24 layers).
**A8.1 (one repair, bounds and bars unchanged):** lr 1e-4; a fixed curriculum of facts and digits (one unit one digit, one unit
two, one unit four, then 2, 3, 6, 12 units; 300 updates per stage, then the mixed N in {3, 6, 12} of A8) so signal exists before
difficulty grows; an ordinary-QA guard every 300 updates that stops the run if it falls under 40% (Base 46%). Evaluation points,
controls, bars and the close-out rule are as in A8. If A8.1 also fails, the carry question is closed for this recipe.

**A8.1 refinements (made after attempt 2's guard stop and two short diagnostics, before the repaired run; development
diagnostics, no evaluation panel).** Attempt 2 (lr 1e-4) also collapsed (guard stop at update 300, ordinary 2.4%): one Adam
step at 1e-4 moves the logits by about 4 and the first stage was solvable through the 3-token convolution state (loss 0 by
update 10). Diagnostics: with the facts followed by a filler line (so none sits in the convolution window) and lr 1e-5, a single
fact is carried through the GDN recurrent state within about 50 updates with ordinary behaviour preserved. A8.1 therefore uses:
**lr 1e-5; a padded prefix (`recall_prefix_pad`) in training and in the fine-tuned model's evaluation; an adaptive curriculum**
(stage advances when the mean loss of the last 50 updates is < 0.05, at most 500 updates per stage; stages one unit one digit,
one unit two, one unit four, two, three, six, twelve units; then mixed N in {3, 6, 12}); everything else as A8.

### A8.1 result at the registered cap, and the bounded continuation A8.2 (registered before it runs)

At 3,000 updates (adaptive curriculum reached 12 units at update ~1,700): GDN-only exact 4-digit recall from the fixed-size state
alone **94% (N=3), 70% (N=6), 29% (N=12), 4% (N=24)**, against 0% for Base in the earlier measurement; ordinary QA 58.5% (Base 46.3%).
The bars (N=6 >= 80%, N=24 >= 50%) are not met; the close-out rule (GDN-only < 20% at the cap) is not triggered. Because N=6
rose from 39% to 70% over the last 1,000 updates, **A8.2** continues the same run (adapters and optimizer restored,
curriculum stage restored) to **5,000 updates** (reduced from 6,000 after the charge was tallied), evaluating at 4,000 and 5,000 on fresh worlds with the same bars; it stops at
5,000. The no-exemplar Base baseline in the identical evaluation format (needed for the full-cache bar) and the registered
label-shuffle control (800 updates, same recipe, answers unrelated to the prefix) are run in the same window. A8's experiment allowance
(7,200 s) is raised to 9,500 s for this continuation and its controls, inside the lineage's approved training ceiling.


## A9 (2 December 2026): lineage n2, twin and cost test for the carried native state

Frozen before any n2 outcome. Motivated by the retrofit literature review
(`docs/LOOPQWEN_RELATED_WORK_2026.md`): n1 lacked a same-recipe twin, an equal-cost comparison and a
benchmark retention test with a margin.

**Arms** (identical LoRA, rank 16, scale 2, keys as n1, lr 1e-5, accumulation 4, seed 1, 2,500 updates,
identical recall-episode stream and curriculum-stage schedule):
- **T (twin):** all four episodes per update trained with the *full* cache (prefix kept), loss on the answer.
- **M (mixed carry):** per update two episodes with the carry loss (GDN state only, empty KV) and two with
  the full-cache loss. The adaptive curriculum advances on the carry-loss history; its stage-change steps are
  recorded and replayed for T.
- **C (reference only):** the n1 carry-only checkpoint at 5,000 updates, evaluated with the same code.
- **Base:** adapters off.

**Evaluation** (frozen pair seeds, 60 pairs per size, sizes 3/6/12/24/48 units, final checkpoints; 3/6/12/24 also at
update 1,250): own-correct for conditions full, kv_only, gdn_only, none and donor-follow for gdn_donor. Retention:
the 600-item multiple-choice panel `research/diagnostics/loopqwen-n2/mc_panel.json` (first 300 ARC-Challenge and first
300 SciQ items), length-normalised log-likelihood, paired item bootstrap (10,000, seed 31027).
Cost: measured bytes of the serialised state versus the KV cache at each size, and the answer-step latency from each.

**Bars** (decided before running):
- **H1** carry training is what installs state recall: T gdn_only <= 10% at N=6, and M gdn_only >= 50% at N=6 and >= 40 points above T (the bar is lower than n1's 80% because M spends half its updates on the carry loss and runs 2,500 updates; n1's carry-only run reached 70% at 3,000).
- **H2** the mixed objective keeps full-cache ability: M full-cache own-correct at N=12 >= T's minus 10 points.
- **H3** retention: lower 95% bound of (arm - Base) on the panel > -3 points, for M and for T.
- **H4** cost: at the first size whose KV bytes exceed the state bytes, M gdn_only >= 50%.
- Donor-follow and shuffle-style controls are inherited from n1 and are not re-run.

**Stop rules.** Ordinary-QA guard < 0.40 stops an arm (reported); train ledger ceiling 16,200 s and measure ceiling
7,200 s in a separate n2 ledger; one seed per arm, so no claim is made about seed variance; an arm that misses a bar is
reported as missed, not repaired in this lineage.
