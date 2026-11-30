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
