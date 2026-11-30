#set document(title: "LoopQwen v3: Where is performance lost when a shared transition carries state?", author: "LoopQwen-MLX", date: datetime(year: 2026, month: 11, day: 29))
#set page(paper: "a4", margin: (x: 19mm, y: 19mm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.68em)
#set heading(numbering: "1.")
#let ink = rgb("#204656")
#show heading: set text(fill: ink)
#text(size: 23pt, fill: ink, weight: "bold")[LoopQwen v3]
#linebreak()
#text(size: 15pt)[Where is performance lost between reading a prompt, updating state and saying the answer?]
#parbreak()
Research draft · 29 November 2026 · Native Apple MLX (arm64 Metal) · LoopQwen-MLX. Rendered with the repository-pinned Python `typst` 0.15.2.

= Question

With a frozen Qwen3.5-0.8B-Base front end, can a small shared learned transition reliably compose new operations and carry a useful state across a context boundary? The v3 design moves the recurrence outside the decoder: a read-only prompt evidence bank, eight 128-wide slots, one shared gated transition run K times, and a zero-initialised residual bridge before the frozen vocabulary head. Module-off is an exact bypass of Base.

= The integrated fit failed

The original 2.8M-parameter module and one registered pivot (P1, entity-local slots with initial-state and progress supervision, 1.6M parameters) were fit to 2.5M and 5M positions. On the development panel (187 three-transition prompts) the best original checkpoint scored 33/187 against untouched Base 31/187 (15 wins, 13 losses): indistinguishable from Base. At 1M it scored 27/187. P1 at 5M scored 2/187; K1 and K3 text were identical on 187/187 and K3 hit the 40-token cap on 185. Typed starting-state fields were at chance for routing and about 0% for ledger. The module could memorise one fixed batch (loss 2.3 to 0.03), so the plumbing is sound. The original locked panels were never read. An earlier reading of these results, that the Qwen bank cannot support entity extraction, is withdrawn below.

= Diagnostic lineage d1

All sets are fresh, with structural groups and effective token sequences disjoint from every earlier panel; criteria were frozen before any result (registration amendments A4 and A5).

== Fact accessibility

#table(columns: 3, stroke: 0.4pt + luma(160),
  [Held-out per-field accuracy], [Routing start node], [Ledger stocks and prices],
  [blind, final bank], [95.7%], [67.6% (4.9% full vector)],
  [blind, middle-layer bank], [98.8%], [99.8% (98.6% full vector)],
  [aligned to gold spans, final (analyst control)], [99.7%], [99.2%],
  [literal token, blind], [28.0%], [40.6%],
  [label-shuffle, final blind], [11.9%], [21.7%],
  [majority class], [10.3%], [21.2%])

Mid minus final, blind: +3.0 points for routing (below the +20 bar) and +32.1 for ledger (group-bootstrap interval +29.7 to +34.5). The facts are present in the final bank for both families; only ledger needs the middle layer for blind access. Aligned and literal cells are analyst controls, never model inputs.

== Clean-interface execution

A typed verified starting state and typed operations feed one compact shared transition whose own state vector is the only state carried between steps. References create labels and score outputs, never transitions. Training uses one to three steps with intermediate supervision; evaluation uses unseen six-step programs and a 7-8 step stress slice.

#table(columns: 4, stroke: 0.4pt + luma(160),
  [Six-step complete state], [Baseline], [Repaired, fresh groups], [Locked bar],
  [Routing], [36.7%], [98.7% (300 cases, 300 groups)], [50%],
  [Ledger], [7.7%], [10.8% (no repair helped)], [50%])

The baseline routing transition is exact to its training depth and then drifts (1.00, 1.00, 0.997, 0.947, 0.75, 0.33 by step). A frozen five-configuration grid, selected on 120 separate development cases, chose LayerNorm on the state plus training-time state noise (sigma 0.3): development six-step 27.5% to 97.5%; on fresh cases 98.7%, with 98-100% at seven and eight steps, later-query cases 98.7%, and a retained-state advantage over a same-work reset of +75.0 points (lower bound +70.0). Ledger fails at exact total arithmetic after a single operation (41%) while stock and price are about 100%; per first operation kind the exact total is 38-54%. Noise, normalisation, digit-wise totals and supplying the starting total did not change this, so the failing link is exact product-sum arithmetic by a small MLP, not drift or memory. (Superseded in part by lineage m1 below: with a much larger streamed training set the step-one exact total is 99%, so that step-one failure was a data-scale limit, while arithmetic drift over longer programs remains.)

== Counterfactual handoff

The state after a three-operation prefix is serialised to float32 bytes and a new episode receives only the bytes and the suffix. Donor prefixes differ in one consequential fact; the suffix is identical; the reference verifies a different outcome.

#table(columns: 3, stroke: 0.4pt + luma(160),
  [Condition], [Routing own / donor (n=44)], [Ledger own / donor (n=100)],
  [restore], [100 / 0], [14 / 0],
  [reset (zero state)], [43 / 46], [0 / 0],
  [swap], [0 / 100], [1 / 7],
  [noise matched to the partial intervention], [100 / 0], [9 / 0])

Routing state sufficiency passes in the clean typed arm: restore beats reset by +56.8 points (lower bound +40.9) and reaches 100% absolute. For ledger the swap moves donor-differing fields to the donor 43.9% of the time against about 4% for controls, so the state holds the changed content, but downstream arithmetic fails. Single-slot mapping found no development signal (the state is distributed), so partial-slot interventions are null controls, not a localisation result.

= Hidden-history memory (lineage m1)

The d1 results leave one question open: can a compact learned state preserve information that the current visible state shows nowhere but a later operation needs? The fixture, reproduced with both independent references: one bolt at \$2, other lines empty; prefix A adds a persistent 10% total discount, prefix B 20%. Both leave stocks [1,0,0], prices [2,3,2] and a \$1 visible total; the identical suffix receives two bolts and the totals are \$5 and \$4. A fresh panel (frozen before any model touched it; amendment A6) holds 150 depth-3 pairs (24 groups) and 200 six-operation pairs (188 groups) with balanced edits (percentage, discount-versus-fee, order of two total operations), a visibly-different control, a no-effect control, an unseen-percentage panel (15%), relabelling, and 300 single six-operation cases. Every rendition states the persistence rule, and suffix inputs are asserted identical within every pair.

The executor takes typed starting facts and typed operations, uses a fixed-size state (8 slots of 48 floats) with an explicit ordered pending-policy queue, and never lets a reference apply a transition. With streamed training data the exact total after one operation is 99%, so the d1 ledger failure was a data-scale problem.

#table(columns: 3, stroke: 0.4pt + luma(160),
  [Test panel (repaired arm, scored once)], [Result], [Bar],
  [depth-3 complete-pair success], [24.7% (arm A 11.3%)], [60%],
  [boundary reset / per-step reset / snapshot-only], [0% / 0% / 0%], [-],
  [normal minus boundary reset (group-paired)], [+24.7 points, lower bound +17.5], [lower bound > 0],
  [directional swaps], [51.3% / 44.0%], [60% each way],
  [six-operation pairs], [1.5%], [60%],
  [six-operation complete state], [20.7% (by step 99, 91, 77, 58, 36, 21)], [50%])

The state does carry the hidden policy: the decoded policy differs between the two members in 100% of depth-3 pairs, policy types are 100% exact, and removing the state (boundary reset) or giving only the visible snapshot loses every pair. The registered memory claim is nevertheless not earned. The binding failure is exact arithmetic compounding past the three trained operations (first failures are line operations that change the subtotal, not total-level ones) and a pending-policy queue never trained past three entries. The unseen 15% percentage scores 11%, so neither a new rule learned nor a clean composition. One repair (floor-sensitive small-value cases) lifted depth-3 pairs from 11.3% to 24.7%; the mined hidden-policy training pairs were nearly empty because every group that can form them is held out. Language integration, a bridge and Base comparisons were not run because their gate was not met; 397 charged seconds were used.

= What this establishes and what it does not

Reading is not the main loss. In a clean typed arm a shared transition composes unseen longer routing programs and survives a context boundary once its dynamics are contractive. The earlier module failure was the module and its training, not fact availability for routing; whether feature standardisation alone would have rescued P1 is untested. This is not a statement about text input: typed edge tables and operations were supplied, the probe covered only the start node and starting ledger facts, and no integrated reader, bridge, natural-language or Base comparison was built. Ledger exact arithmetic compounding over operations is the open blocker (see the m1 section).

= Cost and reproduction

About 4,865 of 28,800 charged worker-seconds in total (mechanism 4,330 of 7,200); the d1 task used 1,016 and m1 397 seconds of their authorised windows. Reproduction commands, receipts and per-case records: `docs/LOOPQWEN_V3_DIAGNOSTIC.md`, `docs/LOOPQWEN_V3_MEMORY.md` and `docs/measurements/loopqwen-v3/diag/`.
