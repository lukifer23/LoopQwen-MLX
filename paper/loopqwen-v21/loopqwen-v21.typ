#set document(title: "LoopQwen v2.1: Does extra recurrent depth carry computation?", author: "LoopQwen-MLX", date: datetime(year: 2026, month: 11, day: 29))
#set page(paper: "a4", margin: (x: 19mm, y: 19mm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.68em)
#set heading(numbering: "1.")
#let ink = rgb("#204656")
#show heading: set text(fill: ink)
#text(size: 23pt, fill: ink, weight: "bold")[LoopQwen v2.1]
#linebreak()
#text(size: 15pt)[Does a weight-tied recurrent body learn an iterative computation?]
#parbreak()
Research draft · 29 November 2026 · Native Apple MLX · LoopQwen-MLX

= Question and design

v2.1 asks whether a small decoder can learn an ordered computation, carry a useful
intermediate state, and generalize beyond its training depth. On fresh three-transition
items the repaired checkpoint gained 34.58 percentage points from one to three passes.
Six passes fell short of the registered extrapolation bar, and activation swaps did not
establish a causal state transition. The study ended before a product comparison against
untouched BF16 Qwen3.5-0.8B-Base.

Layers 0–3 are a frozen prelude, 4–15 one weight-tied recurrent body, and 16–23 a frozen
coda. The shared vocabulary head is frozen. Shared rank-16 LoRA sits on every body
layer's attention output and on its MLP up/down projections: 2,359,296 adapter
parameters. A scalar anchor gate and a training-only 557,600-parameter state readout
bring the trainable total to 2,916,897. Pass 0 is the ordinary path. Pass `p >= 1`
re-enters with `h_p = h_(p-1) + sigmoid(a) (A - h_(p-1))`, where `A` is the frozen
prelude state at the same position. The initial mixing weight is 0.2. K1 equals Base
at initialization exactly. The coda reads the actual last recurrent state.

Three worlds supply the computation: conditional routing with changing links and
distractors, an order-dependent parts ledger, and a constrained power allocation ring.
Each has a typed instance, exact intermediate trajectory and endpoint, three training
renderings and a separately authored natural rendering set. The original development and
evaluation panels reused world lineages, as described below. A checked-in Rust module
compiled for `wasm32-unknown-unknown` validates,
steps and checks every case under Wasmtime 51.0.0 with 50M fuel, 64 MiB memory, 64 KiB
input, a 2 s wall guard and no guest imports. An independently written Python reference
agrees on 288 gold cases and a seeded malformed/illegal/overflow/budget suite.

= Fit and selected checkpoint

The prospective registration fixed the hypotheses, cohorts, thresholds, analysis and
24-hour core budget before the first update. The fit used 3,006 training worlds and 220
ordinary preservation rows, seven world rows and one preservation row per effective
batch of eight, AdamW at 3e-4 with 5% warmup and cosine decay, and a state-supervision
anneal from 350k to 500k positions. The first milestone was 500k positions. The
registered early signal was K1 < K2 < K3 on development three-transition cases with K3
above 50%; it read 30.6%, 52.8% and 66.7% and passed. Expansion began, then the run was
stopped at the 500k pin by direction. The selected checkpoint is step 491 at **500,853
processed positions** (`pins/mechanism-0.5m`).

*Split deviation.* The development set contains 120 one-transition and 120
three-transition instances. All 240 appear in the original formatted evaluation and
natural panel in another presentation. The 36 early-signal cases came from the
three-transition subset. The original intervals describe the scored cohorts and omit
selection uncertainty. The repair evaluated on fresh lineages after rebuilding an
initial natural panel that overlapped its fit.

The content-addressed store rotates verified checkpoint generations and preserves the
selected pin. The fit took **1,598.9 synchronized seconds** of update work and peaked at
3.60 GiB. The original evaluation generated 4,400 answers at a 2.09 GiB peak.

= Results

== Three-transition depth

Same weights, same frozen prompts, 40 evaluation lineages per family in two renderings.

#table(columns: (1.2fr, 1fr, 1fr, 1.6fr), align: (left, right, right, right), stroke: 0.35pt + luma(180), inset: 5pt,
  table.header([Family], [K1], [K3], [Difference, paired 95%]),
  [Routing], [39/80], [56/80], [+21.25 \[+7.50, +36.25\]],
  [Ledger], [8/80], [9/80], [+1.25 \[-7.50, +11.25\]],
  [Power], [36/80], [80/80], [+55.00 \[+40.00, +70.00\]],
  [*Pooled*], [*83/240*], [*145/240*], [*+25.83 \[+17.50, +34.58\]*],
)

The interval resamples 120 whole lineages, 10,000 draws, seed 21027. K3 solved
**+25.83 points** more than K1, and routing and power both clear +10 points with a
positive lower bound. The pooled K3 accuracy is **60.42%**, below the registered 70%
absolute bar; the ledger family at 11.25% accounts for the gap.

== Deeper than trained

On 240 unseen six-transition cases, K3 solved 102 (42.50%) and K6 solved 84 (35.00%).
The paired K6 − K3 difference is **−7.50 points** [−12.08, −3.33], and K6 misses the
50% bar. The three-transition depth curve is K1 33.3%, K2 54.2%, K3 62.5%, K4 50.0%,
K6 40.8% on the table rendering. On one-transition cases K1 and K3 are the same
(167/240 and 166/240) while K6 falls to 59/240. These depth curves show a loss beyond
the trained depth on this checkpoint and task set.

== Donor-state intervention

Thirty-two routing pairs were selected by gold structure. After the first pass the
recipient's final-prompt hidden vector was replaced with the donor's; the recipient's
prompt and anchor were fixed; the implied endpoint was computed independently from the
donor's first state through the recipient's remaining legs.

#table(columns: (1.5fr, 1.2fr, 1fr), align: (left, right, right), stroke: 0.35pt + luma(180), inset: 5pt,
  table.header([Condition], [Implied endpoint], [Mean margin]),
  [Unpatched recipient], [19/32 (59.4%)], [+0.2291],
  [Donor state], [19/32 (59.4%)], [+0.2359],
  [Matched-norm noise], [18/32 (56.3%)], [+0.1789],
  [Same-state donor], [19/32 (59.4%)], [+0.2310],
)

Donor minus unpatched is **0.0** [0.0, 0.0] over the 32 pairs. The swap did not steer
the answer.

The repair repeated the test with stronger donations on fresh pairs: the aligned tail
span, the span of every token-identical position, the **whole carried tensor** after pass
one, and a pre-recurrent donor that patches the anchor before any pass.

#table(columns: (2.1fr, 1fr, 1fr), align: (left, right, right), stroke: 0.35pt + luma(180), inset: 5pt,
  table.header([Condition], [Parent], [Repaired child]),
  [Unpatched], [4/32], [5/32],
  [Donor, last token], [4/32], [5/32],
  [Donor, aligned tail span], [5/32], [5/32],
  [Donor, token-aligned common span], [4/32], [5/32],
  [Donor, whole carried tensor], [4/32], [5/32],
  [Donor, pre-recurrent anchor], [4/32], [5/32],
  [Same state / matched noise], [3–4/32], [0–5/32],
)

The swap ladder failed the control criterion on both checkpoints. In a single parent
sanity-check pair, donor and recipient differed by 13.5% in relative L2 after pass one.
Zero, whole-donor and noise patches changed the second exit by 82%, 8.8% and 121%,
respectively. This establishes that the hook perturbs activations. Noise was scaled to
the activation norm, and its displacement from the recipient was much larger than the
donor's. These magnitudes cannot identify the information used by the next pass. Prompt
rereading and state representations that the swaps did not isolate remain possible.

== Natural answers

On 380 original natural renderings the probe format moved from 43.42% at K1 to 46.32%
at K3 (+2.89 points, 95% −3.16 to +8.95). The published free-generation figure was a
scoring error: the natural power prompt asks the model to "say it did not balance" and the
scorer recognised only `INFEASIBLE`/`UNBALANCED`, so a correct answer in the requested
sentence counted as a failure. Under the corrected scorer free generation moved from
**81/380 to 94/380 (+3.42 points, 95% −1.32 to +8.16)**. The interval spans zero and
the cohort shares instances with development as described above. The corrected scorer rejects
34 answers that claim failure on a feasible ring, and reports incomplete and contradictory
answers separately. The original gate and grades are untouched; the rescore is a separate
receipt, and the exact accepted sentence reproduces the published correction (93 at K3, 80
at K1) before the broader rule adds two further correct verdicts.

#pagebreak()
= The repair

One repair was registered before any child update: supervise the successive ledger states
through the ordinary vocabulary head at exits 1..T-1, train on one to three transitions
only, and keep every mechanism bar unchanged. Before any repair number was read, the same
code regenerated 24 archived holdout cases at K1 and 24 at K3 token for token, so the
parent's behaviour was untouched.

#table(columns: (1.7fr, 1fr, 1fr, 1.2fr), align: (left, right, right, right), stroke: 0.35pt + luma(180), inset: 5pt,
  table.header([Fresh 240-case screen], [Parent], [60K], [120K]),
  [Routing], [56/80], [70/80], [70/80],
  [Ledger (both fields)], [4/80], [5/80], [6/80],
  [Power], [80/80], [80/80], [80/80],
)

The ledger gained **+2.5 points** against the registered +10-point development bar, so the
run stopped at step 119, after 120,328 positions. The locked child scored as follows on
the fresh evaluation cohorts:

#table(columns: (2.4fr, 1.5fr, 1.4fr), align: (left, right, right), stroke: 0.35pt + luma(180), inset: 5pt,
  table.header([Comparison, same items], [Result], [Paired 95%]),
  [Parent K3 → child K3], [143 → 153 of 240 (+4.17)], [+0.00, +8.33],
  [Routing, parent → child], [57 → 68 of 80 (+13.75)], [+3.75, +23.75],
  [Ledger, parent → child], [6 → 5 of 80 (−1.25)], [−7.50, +5.00],
  [Power, parent → child], [80 → 80 of 80], [—],
  [Child K1 → K3], [70 → 153 of 240 (+34.58)], [+28.33, +40.83],
  [Child K6, unseen six-transition], [105 of 240 (43.75%)], [—],
  [Child K6 − K3], [−0.42], [−3.33, +2.08],
)

At fixed K3, the child gained 4.17 points over the parent on the same items, with
routing providing the net gains. The two checkpoints have different weights. On the
one-fact ledger panel the parent answered 2 of 40 presentations and the child 3.
Both scored **0 of 20** on getting the original and edited answer correct together.
The natural probe stayed at 51/100. Free generation rose from 29 to 38 correct and
from 36 to 61 complete. Routing went from 7/30 to 17/30 correct, ledger stayed at 0/40,
and power went from 22/30 to 21/30. On fresh six-transition items the child at K6
scored 105/240 versus 106/240 at K3. At both depths the child called all 80 power
instances infeasible, matching 49 gold labels and missing all 31 feasible cases.
The earlier parent's six-transition result uses a
different cohort, so this study leaves the effect of the repair on extrapolation unresolved.

#pagebreak()
= Gate disposition

#table(columns: (2.2fr, 1fr), align: (left, left), stroke: 0.35pt + luma(180), inset: 5pt,
  table.header([Registered condition], [Result]),
  [K3 − K1 ≥ +10 points in at least two families], [Passed],
  [Pooled paired 95% lower bound above 0], [Passed],
  [Pooled K3 accuracy ≥ 70%], [Missed: 60.42%],
  [K6 − K3 positive, lower bound above 0], [Missed: −7.50],
  [K6 accuracy ≥ 50%], [Missed: 35.00%],
  [Intervention beats unpatched, noise, same-state], [Missed: 0.0],
  [Repair screen: +10 ledger points, loss ≤5 points elsewhere], [Missed: +2.5],
  [Repair: parent → child on fresh items], [+4.17 \[+0.00, +8.33\]],
  [Repair: K3 ≥ 70%], [Missed: 63.75%],
  [Repair: K6 − K3 positive], [Missed: −0.42],
  [Repair: K6 ≥ 50%], [Missed: 43.75%],
  [Repair: intervention follows the implied endpoint], [Missed: 5/32 vs. 5/32],
)

The mechanism gate and its permitted repair both **missed**. The repair missed its
development screen and four of the six unchanged bars. Memory, curriculum and product
evaluation remained unopened.
Storage/recovery, the native decoder and the portable verifier passed independently:
K1 was exact at initialization, cached and incremental execution agreed within 1.02%,
the store survived staged-write, corrupt-generation, interrupted-cleanup and
leased-eviction faults, and the wasm verifier had no guest imports.

= What this settles

At fixed weights, three passes improve structured answers on the tested tasks. The
fresh repair cohort supports this depth effect, with gains concentrated in routing and
power. The study leaves the causal mechanism unresolved and supplies no positive evidence
for six-step extrapolation or broad product quality.

A follow-up could separate immutable prompt evidence from a small learned recurrent state.
The verifier would supply training labels and test references. The model would write its
own state at inference. Matched-step state resets and targeted swaps would test whether
later passes use that state, and ordinary generation would test whether the result
survives delivery.

= Related work

Geiping et al. show test-time depth scaling in a 3.5B recurrent language model trained
from scratch. Shapiro reports an iterative mechanism retrofitted into Qwen2.5-0.5B-Instruct
and limited zero-shot transfer to verbal tasks. Jolicoeur-Martineau uses a compact
latent state and a shared transition in a solver for structured puzzles. These experiments
motivate testing recurrence and language transfer separately.

#link("https://arxiv.org/abs/2502.05171")[Geiping et al., _Scaling up Test-Time Compute with Latent Reasoning_] ·
#link("https://arxiv.org/abs/2608.11233")[Shapiro, _Retrofitting Recurrent Depth into a Pretrained Language Model_] ·
#link("https://arxiv.org/abs/2510.04871")[Jolicoeur-Martineau, _Less is More: Recursive Reasoning with Tiny Networks_]

= Reproduction

The registration, gate, grades, fit receipt, store qualification, decoder
qualification and cohort manifest are tracked under `research/diagnostics/loopqwen-v21`
and `docs/measurements/loopqwen-v21`. The run guide is `docs/LOOPQWEN_V21.md`; all
worlds, the wasm module and the independent Python reference are in the checkout.
