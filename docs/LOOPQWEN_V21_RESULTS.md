# LoopQwen v2.1 results

**Verdict.** The mechanism gate **missed**, and the one permitted repair missed as well.
On three-transition held-out cases the same weights at K3 solved **+25.83 points** more
than at K1, with positive paired lower bounds in two of three families, but K3 reached
only **60.42%** against the registered 70% absolute bar. The donor-state intervention
produced no directed effect, six-transition cases did not improve at K6. The repair added
text-level intermediate-state supervision: it raised the same weights by **+4.17 points**
on fresh three-transition items (mostly routing), but it did not repair the ledger (+2.5 points against a +10-point development bar) and K6 stayed
below 50%. Two misses close the memory, curriculum, RSI and recurrent product claims.

Two published readings are corrected here. Free generation did not fall; a scorer that
ignored the sentence the natural prompt asks for had scored correct answers as failures.
And the frozen development panel is an exact instance subset of the held-out gate panel,
so the 500K checkpoint was partly selected on items the gate later scored.

Selected checkpoint: **step 491, 500,853 processed positions**, pinned as
`pins/mechanism-0.5m` (manifest `921e4d49...`). Gate receipt:
[gate.json](measurements/loopqwen-v21/mechanism/gate.json) · fit receipt:
[fit-500k.json](measurements/loopqwen-v21/mechanism/fit-500k.json) · all per-case
generations: [grades.json.gz](measurements/loopqwen-v21/mechanism/grades.json.gz)

## Registered depth gate

Same checkpoint, same frozen prompts, scored at the depth actually executed. Three
transitions, 40 held-out lineages per family, two renderings, 240 cases.

| Family | K1 | K3 | Difference (paired 95%) |
|---|---:|---:|---:|
| Routing | 39/80 (48.75%) | 56/80 (70.00%) | **+21.25** [+7.50, +36.25] |
| Ledger | 8/80 (10.00%) | 9/80 (11.25%) | +1.25 [−7.50, +11.25] |
| Power | 36/80 (45.00%) | 80/80 (100.00%) | **+55.00** [+40.00, +70.00] |
| **Pooled** | **83/240 (34.58%)** | **145/240 (60.42%)** | **+25.83** [+17.50, +34.58] |

The interval resamples 120 whole lineages, 10,000 draws, seed 21027. Two families
clear +10 points with a positive lower bound. The pooled K3 accuracy misses the
registered 70% bar; the ledger family at 11.25% accounts for the gap. The gate's first
test therefore passes the breadth and interval conditions and fails the absolute one.

The development signal at the milestone was consistent with this: K1 30.6%, K2 52.8%,
K3 66.7% on 36 development cases. It passed the registered early-signal rule
(`K1<K2<K3` and K3 above 50%) and triggered expansion. The run was then stopped at the
500k pin by direction; later generations 694 and 695 are not the selected checkpoint
and are not scored here.

The first analysis pass inverted the sign of the paired difference. The gate JSON was
recomputed from the saved grades with the later depth first; the receipt records
`recomputed_from_grades`, the grades hash and the same 120 lineages.

## Deeper than trained

Six-transition cases, never used for fitting, same prompts at the executed depth.

| Depth | Endpoint accuracy | K6 − K3 (paired 95%) |
|---|---:|---:|
| K3 | 102/240 (42.50%) | — |
| K6 | 84/240 (35.00%) | **−7.50** [−12.08, −3.33] |

The effect is negative and the 50% K6 bar is missed. On three-transition table rows
the depth curve is K1 33.3%, K2 54.2%, **K3 62.5%**, K4 50.0%, K6 40.8%: the loop
degrades beyond the depth it was trained to use. On one-transition cases K1 and K3 are
the same (167/240 and 166/240) while K6 falls to 59/240. Extra passes help up to the
trained depth and then over-iterate; they do not implement a stable transition
operator that generalizes to more transitions.

## Repair: diagnosis

One permitted repair was registered in a dated amendment before any child update:
supervise the successive ledger states through the ordinary vocabulary head, train on
one to three transitions only, and keep the mechanism bars unchanged.

The diagnosis ran on fresh cohorts that share no lineage with any earlier panel, and it
first reproduced the archived gate from the pinned manifest: **24 holdout cases at K1 and
24 at K3 regenerated token for token**, zero mismatches, so the added patch hook and the
cadence change left the parent's behaviour untouched.

| Fresh 240-case panel, step 491 | K1 | K3 |
|---|---:|---:|
| Routing | 54/80 | 56/80 |
| Ledger | 6/80 | **4/80** |
| Power | 15/80 | 80/80 |
| **Pooled** | **75/240 (31.25%)** | **140/240 (58.33%)** |

The ledger failure is arithmetic, not retrieval: at K3 the queried quantity was right on
54/80, the total on **7/80**, and both on 4/80. The most common total error is off by
+1 (15 cases), then +2 (10) and −3 (9). In free-form answers on 40 cases the child-free
counts are 24→27 quantities and 2→6 totals, with only 2 of 40 stating all three line
values correctly.

## Repair: the carried state is mostly context

The registered transplant was a single boundary vector. The repair measured a stronger
ladder on the same frozen weights and pairs: the historical last-token swap, an aligned
tail span, an aligned span of every token-identical position, the whole carried tensor,
and a pre-recurrent donor that patches the anchor before any pass. Controls were
unpatched, same-state, matched-norm noise on the same span and the pre-recurrent donor.

| Condition | Implied endpoint preferred |
|---|---:|
| Unpatched | 4/32 |
| Donor, last token (historical) | 4/32 |
| Donor, aligned tail span | 5/32 |
| Donor, token-aligned common span | 4/32 |
| Donor, whole carried tensor | 4/32 |
| Donor, pre-recurrent anchor | 4/32 |
| Same-state / matched noise | 3–4/32 |

No donation beats its controls. A direct check explains why and rules out a broken hook:
a zero patch changes the second exit by 82% relative L2, but the donor and recipient
carried states after pass one are only **13.5% apart**, and replacing the whole tensor
moves the second exit by **8.8%** while matched-norm noise moves it by 121%. The state
that pass one carries is dominated by the shared prompt, not by the case's transition
variables, so no transplant of it can steer the answer. This is measured on the parent,
and again on the repaired child in the locked evaluation. [Diagnosis](measurements/loopqwen-v21/repair/diagnose.json)
· [Patch check](measurements/loopqwen-v21/repair/patch-check.json)

## Repair: one fit against the development signal

The child starts from the pinned parent by digest in lineage `repair/seed2141`, with
fresh AdamW moments at step 0 and a 246-step cosine schedule sized to the 250K ceiling.
Each eight-row batch holds two ledger rows, one derived one-fact ledger pair, two routing
rows, two power rows and one ordinary preservation row; the exact sequence hashes to
`3a4f70d5…`. Ledger rows are supervised at every exit: exits 1..T−1 decode the verifier's
intermediate state (`STATE k/T: qty=… | price=… | value=… | total=…`) through the frozen
coda and the ordinary vocabulary head, and exit T decodes the required answer. The
training-only 480-wide readout is dropped, so the child carries **2,359,297** trainable
parameters. No four- or six-transition case entered fitting.

The registered screen uses complete ledger answers — both the quantity and the total
correct — against the parent on the same 240 fresh cases.

| Position | Routing | Ledger | Power |
|---|---:|---:|---:|
| Parent (0) | 56/80 | 4/80 | 80/80 |
| 60,000 | 70/80 | 5/80 | 80/80 |
| **120,000** | **70/80** | **6/80** | **80/80** |

The ledger gained **+2.5 points** against a +10-point bar with routing +17.5 and power
unchanged, so the run stopped at the milestone instead of advancing to the ceiling. Nine
hundred and ninety seconds of evaluation then measured the locked child. [Fit](measurements/loopqwen-v21/repair/fit.json)
· [Screen decision](measurements/loopqwen-v21/repair/screen-decision.json)

## Repair: locked evaluation on fresh items

Two hundred and forty three-transition cases, 240 six-transition cases, 100 natural
renderings, 40 one-fact ledger pairs and 32 intervention pairs, none used before.

| Comparison, same items | Result | Paired 95% |
|---|---:|---:|
| Parent K3 → child K3 | 143/240 → **153/240** (+4.17) | [+0.00, +8.33] |
| Routing, parent → child | 57/80 → **68/80** (+13.75) | [+3.75, +23.75] |
| Ledger, parent → child | 6/80 → 5/80 (−1.25) | [−7.50, +5.00] |
| Power, parent → child | 80/80 → 80/80 | — |
| Child K1 → child K3 | 70/240 → 153/240 (+34.58) | [+28.33, +40.83] |
| Child K6, unseen six-transition | **105/240 (43.75%)** | — |
| Child K6 − child K3 | −0.42 | [−3.33, +2.08] |

The repair raised the same weights' three-transition accuracy by 4.17 points, almost all
of it routing. It did **not** repair the ledger: 5/80 against 6/80, and on the one-fact
pairs 3/40 against the parent's 2/40, so a changed price, quantity or operation still
does not move the answer. Natural delivery improved only in free form: the structured natural probe was flat
(51/100 → 51/100), while free generation rose from 29/100 to 38/100 correct and from 36
to 61 complete answers. An earlier reading of 51→63 on the probe path came from natural
lineages that overlapped the fitting seeds; the panel was rebuilt disjoint and the figure
above is the corrected one.

Extra passes still work up to the trained depth and no longer degrade beyond it — K6 on
six-transition cases is flat rather than 7.5 points worse — but K6 neither reaches 50%
nor beats K3, so the same weights still do not solve six-transition problems by iterating
more. The carried-state intervention remains null on the child: the best donation
preferred the implied endpoint on 5/32 pairs, exactly the unpatched count. [Evaluation](measurements/loopqwen-v21/repair/eval.json)
· [Every case](measurements/loopqwen-v21/repair/eval-cases.json.gz)

## Donor-state intervention

Thirty-two routing pairs selected by gold structure. After the first pass the
recipient's final-prompt hidden vector was replaced with the donor's, the recipient's
prompt and anchor were held fixed, and the implied endpoint was computed independently
from the donor's first state through the recipient's remaining legs.

| Condition | Implied endpoint preferred | Mean margin |
|---|---:|---:|
| Unpatched recipient | 19/32 (59.4%) | +0.2291 |
| Donor state | 19/32 (59.4%) | +0.2359 |
| Matched-norm noise | 18/32 (56.3%) | +0.1789 |
| Same-state donor | 19/32 (59.4%) | +0.2310 |

Donor minus unpatched is **0.0** [0.0, 0.0] over the 32 pairs. The swap did not steer
the answer. This is a failure of the registered causal test. It does not by itself
prove that no information is carried: the patch replaces one boundary vector while the
next pass can still attend over the whole recipient sequence, so a distributed carried
state could survive it. What is demonstrated is narrower and is stated that way:
**more recurrent depth improved endpoint accuracy; a single-vector state transplant did
not transfer the computation.**

## Natural answers and free generation (corrected)

On 380 held-out natural renderings, the probe format moved from 43.42% at K1 to 46.32%
at K3 (+2.89 points, paired 95% −3.16 to +8.95). The published free-generation figure
was wrong: the natural power prompt asks the model to "say it did not balance", and the
scorer only recognised the single words `INFEASIBLE`/`UNBALANCED`, so a correct answer in
the requested sentence scored as a failure. Under the corrected scorer free generation
moved from **81/380 to 94/380 (+3.42 points, 95% −1.32 to +8.16)**, not −7.37. The
mechanism checkpoint does not improve unconstrained delivery, and it no longer appears to
damage it.

The correction is published separately from the original gate. The exact accepted
sentence moves the count from 52 to 93 at K3 and leaves K1 at 80, which reproduces the
published correction exactly; the rule as implemented also credits two further correct
infeasibility verdicts, giving 94 and 81, and both cases are listed in the receipt. On
the same panel the corrected scorer still finds 34 answers that claim failure on a
feasible ring, none of which is credited. [Rescore](measurements/loopqwen-v21/mechanism/rescore.json)
· [Per-case audit](measurements/loopqwen-v21/mechanism/rescore-cases.json.gz)

## Gate disposition

| Registered condition | Result |
|---|---|
| K3 − K1 ≥ +10 points in at least two families | Passed (routing +21.25, power +55.00) |
| Pooled paired 95% lower bound above 0 | Passed (+17.50) |
| Pooled K3 endpoint accuracy ≥ 70% | **Missed** (60.42%) |
| K6 − K3 positive with lower bound above 0 | **Missed** (−7.50 [−12.08, −3.33]) |
| K6 endpoint accuracy ≥ 50% | **Missed** (35.00%) |
| Intervention beats unpatched, noise and same-state | **Missed** (0.0 donor−unpatched) |
| Record anneal and free-generation results | Reported (free generation +3.42, not significant) |

The permitted repair **was** then used, and it missed:

| Repair condition | Result |
|---|---|
| Development screen: +10 complete ledger answers, at most 5 lost on routing/power | **Missed** (ledger +2.5, routing +17.5, power 0) |
| Parent → child on the same fresh items | +4.17 [+0.00, +8.33], four fifths of it routing |
| K3 absolute ≥ 70% | **Missed** (63.75%) |
| K3 − K1 ≥ +10 points in two families, positive pooled lower bound | Passed (+38.75 routing, +58.75 power; pooled +34.58 [+28.33, +40.83]) |
| K6 ≥ 50% on unseen six-transition cases | **Missed** (43.75%) |
| K6 − K3 positive with lower bound above 0 | **Missed** (−0.42 [−3.33, +2.08]) |
| Intervention moves answers in the predicted direction | **Missed** (donation 5/32, unpatched 5/32) |

Two misses close the mechanism, memory, RSI and recurrent product claims. The repair is
kept as a measured negative result with a positive side effect on routing, and the
carried-state attribution is now explained mechanically rather than left open.

## What each branch settles

| Branch | Verdict |
|---|---|
| Storage and recovery | **Passed.** 3.12 GiB imported as 25 distinct blobs; all restored hashes matched; staged-write, corrupt-generation, interrupted-cleanup and leased-eviction faults recovered; native optimizer replay exact; v2 archive restored; backup destination recorded non-qualifying. |
| Native decoder | **Passed.** K1 exact; cached and incremental agreement within 1.02%; finite body gradients with frozen prelude/coda/head; K1–K8 cost measured; exact restart. |
| Portable verifier | **Passed.** wasm32 module with no guest imports; 288 gold cases and 15 misspecification variants agree with an independent Python reference. |
| Carried computation | **Not demonstrated.** Extra passes improve three-transition endpoints (+25.83 parent, +34.58 repaired), but no transplant of the carried state moves the answer: donor and recipient states are only 13.5% apart after one pass, and a whole-tensor swap moves the next exit by 8.8% against 121% for matched noise. The depth effect is a repeated-read effect on a context-dominated state, not a state transition. |
| Deeper-than-trained transfer | **Not demonstrated.** K6 is below 50% on both checkpoints; the repair removes the degradation but does not create a transition operator. |
| Intermediate-state supervision | **Failed to repair the ledger.** Text-level supervision of quantities, prices, line values and totals at exits 1..T−1 moved ledger answers from 6/80 to 5/80 on fresh items while routing rose 57/80 to 68/80. |
| Working memory | **Not run.** Closed by the mechanism prerequisite. |
| Matched-time curriculum | **Not run.** Closed by the mechanism prerequisite. |
| Broad product quality | **Not measured.** No development or sealed product cohort was opened. |

## Scorer, retention and the observation that the development panel was not held out

Three correction items complete the sprint, each with its own receipt.

The **scorer** now credits the negative verdict the natural prompt asks for, and reports
complete, incomplete, contradictory and wrong-infeasibility answers separately. The
original gate, grades and receipts are untouched; the rescore is a separate artefact and
it reproduces the published correction exactly under the narrow rule. It also corrects
one published claim: free generation did not fall.

**Retention and cadence** were defective. The writer retired manifests but left their
tensors permanently protected, and the fitter published a full generation on every update
past the 500K milestone. Publication is now bounded to every eight updates plus each
milestone and stop boundary, and a retired generation's tensors are released only after
checking live references, retained generations, pins, protected evidence, shared content
and reader leases. Rotation, corruption fallback, index rebuild, lease refusal and the
legacy stranded-blob path are covered by tests on an isolated store. The real store's dry
run finds **751 generation blobs**, of which **708 are legacy protected orphans totalling
8.26 GB** across steps 16–693, 41 are reachable and 2 are protected without being
otherwise eligible. Nothing was deleted: the legacy group needs an explicit protection
reclassification that no run has made. [Retention dry run](measurements/loopqwen-v21/storage/retention-plan.json)

One earlier measurement does not survive scrutiny. The frozen development panel is an
exact instance subset of the held-out gate panel: the same 240 three-transition instances
appear in both files under different renderings. The registered early signal at 500K was
therefore read on cases the gate later scored, which the registration's own stop rule
forbids. It does not change any scored number, but the 500K checkpoint was partly selected
on held-out items, and every repair panel was built from new seeds for that reason. This
is recorded as a deviation, not repaired retroactively.

## Cost

To the selected checkpoint: **491 updates**, **1,598.9 synchronized seconds** of update
work, peak MLX allocation **3.60 GiB**. The held-out gate scored **4,400 generations**
with a peak of 2.09 GiB. The mechanism stage charged **2,412.5 s** for fitting
including pressure-interrupted attempts and **1,802.5 s** for diagnostics, **1.17 h** of
the 5 h mechanism allowance. Decoder qualification charged 99.3 s. The 24-hour core
allowance remains largely unspent because the prerequisite closed the downstream
stages.

The machine hit transient macOS memory-pressure stops during fitting; each resumed from
a verified generation. The supervisor was stopped once the 500k checkpoint was pinned.
No attempt is missing from the charge ledger.

The repair sprint charged **3,742 s = 1.04 worker-hours** of the two allowed, inside the
two-worker-hour cap and each job's share:

| Repair job | Charged | Allowance | Note |
|---|---:|---:|---|
| Diagnosis | 878.6 s | 20 min | Includes the archived-gate parity check and the full swap ladder |
| Patch-mechanism check | 20 s | — | Same job family as diagnosis |
| Fit | 594.9 s | 50 min | 119 updates to the 120K milestone; one dispatch failed on a missing staging directory and was retried after the fix |
| Evaluation | 2,243.0 s | 45 min | 1,027.4 s and 40 s stopped on memory pressure; 990.3 s completed with a per-phase cache; 185.3 s rebuilt the contaminated natural panel |
| Restore verification | 1.5 s | 5 min | 3 files, zero hash mismatches, answered in 1.5 s |
| **Total** | **3,742 s** | **2 h** | 1.04 h |

Two evaluation attempts died on transient macOS memory pressure before the guards let a
verified-normal window through. The third attempt resumed from a cached phase and
completed all six gates. Peak MLX allocation across the repair was 3.36 GiB, under the
registered 8 GiB ceiling.

## Reproduce

```sh
.venv/bin/python -m scripts.loopqwen_v21_worlds differential
.venv/bin/python -m scripts.loopqwen_v21_worlds cohorts
.venv/bin/python -m scripts.loopqwen_v21_fit
.venv/bin/python -m scripts.loopqwen_v21_mechanism eval --pin pins/mechanism-0.5m
.venv/bin/python -m scripts.loopqwen_v21_mechanism eval \
  --from-grades docs/measurements/loopqwen-v21/mechanism/grades.json.gz

# Corrections
.venv/bin/python -m scripts.loopqwen_v21_rescore
.venv/bin/python -m scripts.loopqwen_store retention plan --output outputs/retention.json

# Repair
.venv/bin/python -m scripts.loopqwen_v21_repair_worlds build
.venv/bin/python -m scripts.loopqwen_v21_repair_diagnose
.venv/bin/python -m scripts.loopqwen_v21_patch_check
.venv/bin/python -m scripts.loopqwen_v21_repair_fit
.venv/bin/python -m scripts.loopqwen_v21_repair_eval
.venv/bin/python -m scripts.loopqwen_v21_repair_restore
```

The locked child is `pins/repair-child`, manifest
`3446402536bbf29da67014f32648cab55ee221989bb80be99291272dc776109a`, step 119,
120,328 positions, parent `921e4d49…`. Restore it with

```sh
.venv/bin/python -m scripts.loopqwen_store materialize \
  3446402536bbf29da67014f32648cab55ee221989bb80be99291272dc776109a outputs/repair-restore
```

The selected generations, cohort hashes, log cursor and code/data identities are in the
store. The v2.1 run guide is [here](LOOPQWEN_V21.md).
