# LoopQwen v2.1 prospective registration

Frozen before the first v2.1 parameter update. This registration is the decision rule
for the study. Implementation defects may be corrected inside their stage with a
receipt. A change to a hypothesis, cohort, threshold or analysis is a dated amendment
written before the affected fit; the superseded rule stays in this file.

## Provenance

- Starting checkout `9c99191bf6a4649a7027431e5ca706c2ca2e3920`. v2 closed at
  `7dcb972`; the three later commits only record the v2 stop, restore commands and
  storage receipts.
- Pinned model: `Qwen/Qwen3.5-0.8B-Base`, revision
  `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Certified BF16 text tensors
  `98a608c74cfb5ca1beb41c33f76dfd119e5e69eeefabda089eb2c077eac23617`.
- 24 layers, hidden 1024, BF16, hybrid linear/full attention (full attention at
  layers 3, 7, 11, 15, 19, 23). Native MLX/Metal on the 18 GiB M3 Pro.
- New lineage namespace: `loopqwen-v21`. Historical weights, papers, registrations
  and restore paths are preserved unchanged.
- Store: configured outside the checkout. See `store.json` in this directory.

## Product question and its two arms

The public product comparison uses exactly two models: the locked trained LoopQwen
v2.1 candidate at its selected serving depth and the pinned untouched BF16 Qwen Base
at ordinary depth, both with reasoning enabled. Effects from this pair are whole-model
effects. Pass-count, memory, curriculum and intervention comparisons use the same
weights and answer narrower research questions; their outputs and claims stay
separate and are never pooled with the product estimate.

## Hypotheses

- **H1 carried computation.** A weight-tied recurrent body trained with per-pass state
  supervision solves ordered three-transition problems better at K3 than the identical
  checkpoint at K1, because later passes carry and update intermediate state.
- **H2 extrapolation.** The same checkpoint at K6 solves unseen six-transition problems
  better than at K3, through repeated application of one learned transition operator.
- **H3 working memory.** Four per-position latent registers carry more than one
  intermediate value across passes and improve a predeclared multi-state subset.
- **H4 curriculum.** Adaptive selection improves sample efficiency at matched updates,
  but not necessarily at matched end-to-end time, over a static stratified curriculum.
- **H5 product.** Extra recurrent depth, once the mechanism works, produces a
  measurable broad quality advantage over untouched Base at a common deadline without
  ordinary regression.

## Decoder

- Layers 0-3 frozen prelude. Layers 4-15 one weight-tied recurrent body. Layers 16-23
  frozen coda. Shared frozen vocabulary head (tied embeddings).
- Shared rank-16 LoRA (`scale=2`, dropout 0) on every body layer's attention output
  projection and on its MLP `up_proj` and `down_proj`. No adapters in the prelude,
  coda or head. The attention output projection has a 2,048-wide input because of the
  Qwen output gate, so the body adapters hold 2,359,296 parameters. The scalar anchor
  gate and the training-only 557,600-parameter state readout bring the total to
  2,916,897, under the 6M ceiling. The readout is never exported for serving.
- Re-entry for pass `p>=1`: `h_p = h_{p-1} + sigmoid(a) * (A - h_{p-1})`, where `A`
  is the frozen prelude state of the same token position. `a` initialized so the
  blend starts at 0.2 and is learned. Pass 0 has no blend, so K1 equals Base at
  initialization exactly.
- The coda reads the actual last recurrent state. K is fixed for the whole sequence
  or tool conversation. K1, K2, K3, K4, K6, K8 cost 24, 36, 48, 60, 84, 108 decoder
  layer visits per token.
- Train through K3. K4 and K6 are extrapolation-only. K8 is an affordable stress
  probe.
- Training-only shared state readout: one `Linear(1024, 480)` head over the last
  prompt position, split into fields (routing node 32, ledger 3 x 64, power 4 x 64),
  masked per family. It never enters serving or export.
- Mechanism fitting loss: answer cross-entropy at the required exit (T = number of
  transitions; exit T), plus state cross-entropy on the last prompt position at
  passes 1..T-1. Weight 1.0 each. State supervision anneals linearly from 1.0 to 0
  over the last 30% of the milestone, then endpoint-only training continues.
- Optimizer AdamW, global clip 1.0, lr 3e-4, 5% warmup, cosine to 10% of peak.
  Gradient accumulation to an effective batch of 8 sequences. Sequence cap 192
  tokens for mechanism rows, 256 for preservation rows.
- Preservation interleave: 15% ordinary chat/knowledge rows, supervised at K1 and K3
  with the same endpoint, so extra passes learn to be no-ops on ordinary input.

## Worlds and verifier

Three deterministic families, each with a typed instance, legal transitions, exact
intermediate trajectory and endpoint:

1. **Routing.** Directed conditional edge table, distractor edges and conditions,
   start node, 1-6 ordered legs. Endpoint is a node.
2. **Ledger.** Three SKUs with stock and price; ordered receive, ship, discount and
   split operations with integer quantities and exact cents. Endpoint is a stock and
   a total.
3. **Power/scheduling.** Four entities, capacities and demands; ordered assign, shift
   and verify operations with local constraints. Endpoint is an allocation or an
   infeasibility verdict.

Three training renderings per family (table, work order, report). An independently
authored natural rendering set uses different labels, ordering, topics, irrelevant
edits and missing-information cases; it is never used for fitting. Splits are by
underlying lineage (graph or program identity), by operator composition, and by
renderer. Every enrolled case records whether its held-out test changes the instance,
the surface form, the operation, or several.

The portable verifier is a Rust module compiled to `wasm32-unknown-unknown`, run by a
pinned Wasmtime host with fuel, linear-memory, input-buffer and wall-time limits, and
no filesystem, network or clock imports. An independently written Python reference
cross-checks every enrolled gold case and a seeded differential suite covering
malformed instances, illegal moves, reordered fields, overflow and budget exhaustion.
Any disagreement invalidates the affected case until resolved.

## Cohorts

Mechanism training uses 1,000 lineages per family (3,000 lineages), balanced over
1, 2 and 3 transitions and the three renderings, plus 450 preservation rows. No
held-out lineage, natural rendering or sealed item enters fitting.

Mechanism primary panel: 40 held-out lineages per family for three-transition cases and
40 per family for unseen six-transition cases, scored with the same prompts at K1, K2,
K3, K4 and K6. Natural rendering panel: 40 held-out lineages per family, three
transitions. Intervention pairs: 32 per family, selected by gold structure before any
generation is observed. All panel hashes are frozen here and in `cohorts.json` before
the fit.

Product development: six equal families, eight independent source groups each, with
original and edited document variants, four real tool jobs, and fresh upstream items
disjoint from all v2 development, v2 sealed and v2.1 fitting sources. Documents use
complete 2-8K inputs; six sources also have 8-16K versions. Long-document opening is
conditional on a measured gain in the 2-8K band.

Sealed confirmation and replication: 80 independent source groups per family, 520
requests, 120 longer-output groups each, plus 40 long-document groups. They are newly
enrolled for v2.1 from upstream items disjoint from training, development and every v2
item, compiled into the ignored vault, and released only by hash after the development
gate passes. The source-paired power simulation uses the 18-group development pilot at
the registered alternative (Base 0.48, candidate 0.65) and must reach at least 80%
simulated probability for the primary macro/relative gates before unsealing.

## Decisions

All intervals are paired two-sided percentile 95% intervals, 10,000 resamples, seed
21027, resampling entire paired source/lineage clusters within family and weighting
families equally. Relative lift is resampled directly from `(L-B)/B`; a zero-Base
family is ineligible for relative breadth and its relative lower bound is reported as
undefined. Every gate is evaluated on exact stored scores. Failures and gains are
reported with raw denominators.

### Mechanism gate (core)

1. K3 minus K1 at least +10 percentage points on three-transition held-out cases in at
   least two of three families; pooled source-paired lower bound above 0; pooled K3
   endpoint accuracy at least 70%.
2. K6 minus K3 positive on unseen six-transition cases with paired lower bound above
   0; K6 endpoint accuracy at least 50%; the normal vocabulary head produces the extra
   correct endpoints.
3. Donor-state swaps beat unpatched, matched-norm noise and same-state controls in the
   predicted direction.
4. Record endpoint gains before and after the state-supervision anneal, and free-
   generation accuracy on held-out natural renderings. Probes and natural answers are
   published separately. Free generation is reported, not a pass condition.
5. Degradation beyond the useful depth (K4/K6 on three-transition cases) is reported.

One diagnosed repair is allowed after a miss. It must name the failure it addresses
and run on a fresh matched development cohort. A second miss closes the mechanism,
memory, RSI and recurrent product claims.

### Memory gate (extension, after H1/H2 pass)

Positive paired lower bound and at least +5 points on the predeclared multiple-state
subset; correct directed intervention effects; positive held-out natural endpoint
effect; no material ordinary-task loss at the common deadline. Memory is kept only if
it helps outside the training surface. Bytes and wall time per extra correct answer are
reported.

### Curriculum gate (extension, after the mechanism passes)

At matched trained positions, adaptive selection is reported against static. At matched
end-to-end wall time, the static arm may spend diagnosis, proposal, verification and
selection time on additional real training; all retries and generation are charged.
Adaptive must beat equal-time static by at least +5 points with a positive paired lower
bound and retain ordinary and easy cases. A replication on a fresh curriculum seed is
required before calling the effect dependable. If static wins, the measured static
recipe is used and the finding is kept.

### Product gate

Prerequisite: the mechanism gate passes. Broad fitting then trains ordinary
preservation, verified recurrent rehearsal and natural tasks at K1 and K3, with a
held-out mechanism panel after every natural stage.

Development advancement: at least +8 macro points, at least two new strict tool
successes and two supported edited-document gains on independent sources.

Recurrent product claim: K2 or K3 beats K1 at the same weights by at least +5 points on
a frozen natural reasoning, document and tool diagnostic, with a positive paired lower
bound, ordinary preservation and a win at a common deadline. A K1 product gain is
reported honestly if one appears.

Sealed product bars (unchanged from v2):

- at least +10 absolute macro points, candidate absolute macro at least 60%, and a
  source-paired 95% lower bound of at least +15% relative macro lift;
- at least four of six families with +5 points and +15% relative gains, including chat,
  executed tools, and one of reasoning or documents; at least 50% complete strict tool
  jobs;
- at most a 2-point point-estimate loss in any primary family; paired lower bound above
  -2 points on the expanded public preservation panel; positive gains at the common
  deadline and on the longer-output subset;
- a locked second seed and independent cohort for any replication claim.

Locked serving: identical prompt token IDs, native BF16, reasoning-enabled Qwen
template, greedy sampling, identical tool schemas and callbacks, fixed ordering and 512
generated tokens per turn. Common warm deadlines of 12 s per ordinary request and 30 s
per tool job; failures are charged the deadline. Report prefill, first token, decode,
callback time, peak memory, actual visits, thinking closure, truncation and time to
correct. A pre-enrolled 1,024-token subset uses independent source hashes.

## Resources and accounting

Core allowance **24.0 charged native worker-hours**: qualification 2.0, mechanism
fitting and diagnostics 5.0, broad fitting including replication 6.0, broad evaluation
9.0, restore and offline verification 2.0. Extension **up to 8.0 hours**, unlocked only
by the evidence above: memory 3.0, curriculum 3.0, optional depth selector 2.0.
Extension scores never select sealed runs. Verifier and storage CPU work is accounted
separately and must not start the GPU.

Guards: user-wide GPU lease, memory-pressure stop, at least 1.5 GiB available, swap
growth under 1 GiB, MLX peak under 8 GiB, at least 24 GiB free disk, 32 GiB
maintenance trigger. Working artifacts soft 16 GiB, hard 24 GiB, in the store outside
the checkout. Protected evidence is outside the disposable quota but counted in volume
checks. No transfers to other machines.

The first milestone is 0.5M processed positions. Expansion toward 1.5M requires the
registered early signal: monotone pooled K1 < K2 < K3 endpoint accuracy on the
development subset and K3 above 50% at three transitions. The mechanism candidate is
the fixed K3 checkpoint at the end of the milestone or the anneal, whichever the
registered early signal selects; the selection is made before the held-out panel is
scored.

## Stop rules

- A failed prerequisite closes downstream jobs.
- Resource interruptions resume at a verified generation in normal pressure; stopped
  and retried processes are charged.
- A scientific miss closes its branch after the allowed repair.
- Exhausted stage allowance closes the stage with an unresolved verdict.
- No sealed, public or replication item is used for fitting or checkpoint selection.
- Sealed work opens once, after the development gate and the power condition.
- Every gate, cost, length and failure is reported even when a branch stops.

## Deliverables

Runnable decoder and verifier; store and resume commands; dependency locks; affected
test receipts; a portable replay of real worlds; verified offline model exports;
machine-readable stage state and final decision; a v2.1 paper draft and updated project
docs with a separate verdict for storage and recovery, carried computation,
deeper-than-trained transfer, memory, matched-time curriculum and broad product quality,
each with its measured cost and any unresolved condition.

## Pre-fit implementation corrections

- **2026-11-29, before the first v2.1 update.** The anchor blend is initialized at
  0.2 rather than 0.5. A 0.5 blend replaces half of the carried state on the first
  re-entry and makes untrained K2/K3 nearly random; 0.2 keeps the first re-entry near
  the ordinary path while remaining a learned, bounded convex blend. K1 is unchanged.
- **2026-11-29, before the first v2.1 update.** The registered body adapter count is
  2,359,296, not 2,162,688: the Qwen attention output projection has a 2,048-wide
  input because of its output gate. The training-only state readout is 557,600
  parameters. Total trainable 2,916,897, under the 6M ceiling.

## Amendment 1 — the permitted repair (2026-11-29, before the repair fit)

The mechanism gate missed on three conditions and one repair is allowed. This
amendment names the failure the repair addresses, fixes its cohorts, thresholds,
budget and stop rule before any child update, and leaves every earlier rule above
unchanged and in force.

**Failure addressed.** The ledger family stayed at 11.25% at K3 against 70% for power.
On the published three-transition ledger rows at K3, the query quantity was right on
57/80, the total on 10/80 and the complete answer on 9/80; the same weights at K1
scored 57, 9 and 8. Extra passes therefore did not improve the arithmetic. The parent
was also endpoint-only for the final 150,000 positions of its milestone, because the
registered state-supervision weight annealed to zero, and every intermediate state was
supervised through a 480-wide discrete readout at one position rather than through the
vocabulary head that produces the answer.

**Repair hypothesis.** Supervising the successive ledger states *through the ordinary
vocabulary head* at exits 1..T-1 teaches one pass to mean "apply one transition and
report the state", including quantities, unit prices, line values and total. If that
operator is learned, the same weights should also compose further at K6 without
training on four- or six-transition cases.

**Child.** Lineage `repair/seed2141`, initialised from the pinned parent manifest
`921e4d491c1f6f0d12e2100ee46f25fc38370e922364317cef7051a743750176` by digest, with a
fresh AdamW state at step 0. The training-only discrete state readout is dropped because
the text supervision replaces it; the 4-12-8 decoder, the tokenizer and the serving path
are unchanged. The child records its own code and data identities.

**Data.** One to three transitions only; four- and six-transition cases are excluded
from fitting by assertion. The mix per eight-row batch is two ledger rows, one derived
one-fact ledger pair, two routing rows, two power rows and one ordinary preservation
row. Derived pairs change one price, quantity or operation and keep every other fact
fixed; the verifier supplies both trajectories. Fresh seeds supply every panel; no
parent training, development, holdout, natural or intervention lineage is reused.

**Development screen.** Fixed fresh panel of 40 lineages per family at three
transitions, two renderings (240 cases), scored at K3 with identical decoding. The
repair is read as complete ledger answers against the parent on the same items.

**Milestone and ceiling.** Milestone 120,000 processed positions. Advance toward the
hard ceiling of 250,000 positions only when the milestone screen shows at least +10
percentage points of complete ledger answers over the parent with no more than a 5-point
loss on routing and on power. The locked child is the screened checkpoint the rule
selects. This is a development signal, not a publication claim.

**Evaluation bars, unchanged.** The original mechanism bars still decide: K3 pooled at
least 70%; K3 minus K1 at least +10 points in at least two families with a positive
pooled paired lower bound; K6 at least 50% on unseen six-transition cases with a
positive paired lower bound over K3; and the carried-state intervention must move
answers in the predicted direction against unpatched, same-state, matched-noise and
pre-recurrent donor controls. Complete natural answers are reported separately.

**Scoring correction.** The natural answer scorer is corrected to credit the negative
verdict the natural power prompt itself requests. The correction was verified against
the archived grades before it was used: the exact accepted sentence moves the published
K3 count from 52 to 93 of 380 and leaves K1 at 80. The original gate receipt and grades
are preserved unchanged, and the corrected rescore is published as a separate receipt.

**Budget and stop rule.** At most two charged native worker-hours: 20 minutes of
diagnosis, 50 minutes of fitting, 45 minutes of evaluation and 5 minutes of restore
verification. One repair lineage and one fit; resuming at a verified generation is part
of that fit, a second fit is not. A failure is retried once after a specific fix or a
verified return to normal resource conditions. A miss closes the mechanism, memory,
curriculum and recurrent product claims; learned memory, RSI, adaptive depth and sealed
product evaluation stay gated.
