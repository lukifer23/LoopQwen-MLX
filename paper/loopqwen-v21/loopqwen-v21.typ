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

v2.1 asks whether a small decoder can learn an ordered computation that carries useful
state across repeated passes, generalizes to more transitions than it was trained on,
and improves ordinary answers. The product comparison stays exactly two models: the
locked trained checkpoint and pinned untouched BF16 Qwen3.5-0.8B-Base at ordinary
depth. Depth, memory and curriculum measurements use the same weights and are reported
separately.

Layers 0–3 are a frozen prelude, 4–15 one weight-tied recurrent body, and 16–23 a frozen
coda. The shared vocabulary head is frozen. Shared rank-16 LoRA sits on every body
layer's attention output and on its MLP up/down projections: 2,359,296 adapter
parameters. A scalar anchor gate and a training-only 557,600-parameter state readout
bring the trainable total to 2,916,897. Pass 0 is the ordinary path. Pass `p >= 1`
re-enters with `h_p = h_(p-1) + sigmoid(a) (A - h_(p-1))`, where `A` is the frozen
prelude state at the same position and `a` starts at 0.2. K1 therefore equals Base at
initialization exactly. The coda reads the actual last recurrent state.

Three worlds supply the computation: conditional routing with changing links and
distractors, an order-dependent parts ledger, and a constrained power allocation ring.
Each has a typed instance, exact intermediate trajectory and endpoint, three training
renderings and an independently authored natural rendering set. Splits are by world
lineage. A checked-in Rust module compiled for `wasm32-unknown-unknown` validates,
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
processed positions** (`pins/mechanism/0.5m`). Later generations are not selected and
are not scored here.

Every update published a complete generation to an out-of-checkout content-addressed
store. Resume validates the newest generation, falls back to the previous verified one
and records the rollback. The fit took **1,598.9 synchronized seconds** of update work,
with a peak MLX allocation of 3.60 GiB. The held-out gate generated 4,400 answers at a
2.09 GiB peak.

= Results

== Three-transition depth

Same weights, same frozen prompts, 40 held-out lineages per family in two renderings.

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
(167/240 and 166/240) while K6 falls to 59/240. The loop helps up to the depth it was
trained to use and then over-iterates; it does not implement a stable transition
operator that generalizes to more transitions.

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
the answer. This is a failure of the registered causal test. It does not by itself prove
that no information is carried: the patch replaces one boundary vector while the next
pass can still attend over the whole recipient sequence, so a distributed carried state
could survive it. What is demonstrated is narrower: **more depth improved endpoint
accuracy; a single-vector state transplant did not transfer the computation.**

== Natural answers

On 380 held-out natural renderings the probe format moved from 43.42% at K1 to 46.32%
at K3 (+2.89 points, not significant at this size). Unassisted free generation fell from
**21.05% to 13.68%** (−7.37 points). The mechanism checkpoint helps the structured probe
path and hurts unconstrained delivery.

= Gate disposition

#table(columns: (2.2fr, 1fr), align: (left, left), stroke: 0.35pt + luma(180), inset: 5pt,
  table.header([Registered condition], [Result]),
  [K3 − K1 ≥ +10 points in at least two families], [Passed],
  [Pooled paired 95% lower bound above 0], [Passed],
  [Pooled K3 accuracy ≥ 70%], [Missed: 60.42%],
  [K6 − K3 positive, lower bound above 0], [Missed: −7.50],
  [K6 accuracy ≥ 50%], [Missed: 35.00%],
  [Intervention beats unpatched, noise, same-state], [Missed: 0.0],
)

The mechanism gate **missed** on three independent conditions. The permitted repair was
not used; the run was closed at the selected milestone by direction. Memory,
matched-time curriculum and product were not opened because the prerequisite failed.
Storage/recovery, the native decoder and the portable verifier passed independently:
K1 was exact at initialization, cached and incremental execution agreed within 1.02%,
the store survived staged-write, corrupt-generation, interrupted-cleanup and
leased-eviction faults, and the wasm verifier had no guest imports.

= What this settles

Extra recurrent depth is real on ordered world tasks: the same weights at K3 fix many
cases that K1 gets wrong, with strong routing and power effects. But the evidence does
not show that a carried state is what does the work, the loop degrades beyond its
trained depth, and free-form delivery regresses. The honest close is a depth effect with
an unresolved attribution, not a recurrent product claim.

The next experiment should make the carried-state test load-bearing — patch the whole
carried state, or use the trained readout to locate the intermediate value — and train
an explicit continuation objective before expecting K4/K6. The ledger family needs its
own arithmetic supervision. The 70% absolute bar and the K6 extrapolation test should
stay unchanged.

= Reproduction

The registration, gate, grades, fit receipt, store qualification, decoder
qualification and cohort manifest are tracked under `research/diagnostics/loopqwen-v21`
and `docs/measurements/loopqwen-v21`. The run guide is `docs/LOOPQWEN_V21.md`; all
worlds, the wasm module and the independent Python reference are in the checkout.
