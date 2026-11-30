#set document(title: "LoopQwen v3: small learned state over a frozen Qwen, and where it fails", author: "LoopQwen-MLX", date: datetime(year: 2026, month: 11, day: 29))
#set page(paper: "a4", margin: (x: 19mm, y: 19mm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.68em)
#set heading(numbering: "1.")
#let ink = rgb("#204656")
#show heading: set text(fill: ink)
#show figure.caption: set text(size: 8.5pt)
#let rule = table.hline(stroke: 0.4pt + luma(160))
#text(size: 22pt, fill: ink, weight: "bold")[LoopQwen v3]
#linebreak()
#text(size: 14pt)[A small learned state over a frozen Qwen, and Qwen's own recurrent state: what worked, what failed, what we got wrong]
#parbreak()
Research draft · 29 November 2026 · Native Apple MLX (arm64 Metal), M3 Pro 18 GiB · LoopQwen-MLX. Rendered with the repository-pinned Python `typst` 0.15.2. Negative and mixed results on synthetic tasks; not a claim about general language ability.

#block(inset: 8pt, fill: luma(245), radius: 3pt)[
*Abstract.* We tested whether a small shared learned recurrent module (1.6–2.8M parameters) between a frozen Qwen3.5-0.8B-Base prefill and its frozen vocabulary head can carry state over multi-step operations and across a context boundary. The integrated modules did not beat untouched Base (best development score 33/187 against Base's 31/187). Follow-up diagnostics on fresh, audited synthetic sets located the loss: reading facts from Qwen's features is mostly not the problem (a blind readout recovers a routing start node at 95.7% from the final layer; ledger facts need a middle-layer bank, 99.8% against 67.6%), and in a clean typed arm a shared transition composes unseen six-to-eight-step routing programs (98.7%) once its dynamics are made contractive. A ledger with a persistent total discount tests whether state preserves information the visible state hides: the state does carry it (removing it drops complete-pair success from 24.7% to 0%) but exact arithmetic compounds and the registered memory bars (60% pair success, 50% six-step state) are missed. We also list the claims we stated too strongly and corrected. We then moved the same questions onto the real model: Qwen3.5-0.8B-Base's own fixed-size recurrent (GDN) state carries no recoverable fact across a boundary (0% exact recall against 93–100% for the attention KV), yet a 9.3M-parameter LoRA fine-tune makes it carry (91% at six units, 51% at twelve, causal under donor swaps, shuffle control 0%) at some cost to full-cache recall. The bolt-on-module results are confined to synthetic tasks with typed interfaces; the native-state study is the more informative line.
]

= Introduction

The project began with a practical question: can extra recurrent computation or a small carried state make a sub-billion-parameter model use evidence better than the ordinary model? Earlier phases looped layers inside the decoder. Version 3 moves the recurrence outside: a read-only prompt evidence bank, eight 128-wide slots, one shared gated transition run K times, and a zero-initialised residual bridge before the frozen head, so that module-off is an exact bypass of Base. Everything here runs on native MLX; the Base is pinned (revision `dc7cdfe2…`, certified BF16) and never modified.

This draft reports what happened when we fit it, and then what a sequence of diagnostics (lineages d1 and m1, each frozen in a registration amendment before results) found about *where* the design loses information: reading the prompt, updating state, or saying the answer.

= Related work

Retrofitting weight-tied recurrence into pretrained decoders with a recurrence-depth curriculum has been reported to improve mathematical reasoning at matched compute on real models and data (McLeish et al., 2025, arXiv 2511.07384, on TinyLlama, OLMo and Llama). Entity tracking in language models is studied with the "boxes" task (Kim and Schuster, 2023, arXiv 2305.02363), where code-pretrained models track state changes better, and with probing and mechanistic analyses (Li et al., 2021; Tang et al., arXiv 2605.30233). Two 2026 preprints we have read only at abstract level are relevant: a Qwen2.5-0.5B recurrent-block retrofit (arXiv 2608.11233) and a report that entity tracking emerges below one billion parameters in naturalistic narratives (arXiv 2608.18083). Our work differs in being a small synthetic study with a bolt-on module and typed diagnostic arms; it does not replicate or extend those results. Section 8 reports a study on the native state of the real model, which we recommended after Sections 3–7.

= Setup and harness

Two integer-only families with two independently written exact references that must agree: *conditional routing* (labelled graph, conditional edges, 1–6 moves) and an *order-dependent ledger* (three parts; receive, ship, transfer, reprice, line discount; total-level percentage discount and fee folded in the order given and floored). Splits are by structural group. Four things the harness enforces: a loss that counts only true supervised tokens (an earlier batch bug broadcast per-row lengths into a (B,B,T) mask and scored padding; fixed and tested against an independent reference); separate lineage, world, group, pair and effective-prompt identities with a fail-closed audit; a staged, restart-safe feature cache; and bit-exact restore (the next update after restore equals the uninterrupted update). All native work asserts the Metal device, holds one GPU lease and is charged against a ledger (about 4,865 of 28,800 worker-seconds in total).

= The integrated fit failed

#figure(
  table(columns: 6, stroke: none, inset: 4pt, rule,
    [*Arm*], [*Positions*], [*Dev K1*], [*Dev K3*], [*Routing K3*], [*Ledger K3*], rule,
    [Untouched Base], [-], [-], [31/187], [38.8%], [0%],
    [Original module, best], [250K], [32/187], [33/187], [41.2%], [0%],
    [Original module], [1M], [27/187], [27/187], [33.8%], [0%],
    [Pivot P1 (entity-local slots)], [5M], [2/187], [2/187], [2.5%], [0%], rule),
  caption: [Development panel of 187 three-transition prompts (80 routing, 107 ledger), greedy decoding, 40 new tokens. The best original checkpoint is indistinguishable from Base (15 wins, 13 losses). At 5M, P1's K1 and K3 text were identical on 187 of 187 prompts and K3 hit the token cap on 185.])

Typed starting-state fields were at chance for routing and about 0% for ledger in both arms (the archived ledger score is a seven-way all-or-nothing metric, which hid per-field behaviour). The module could memorise a single fixed batch (loss 2.3 to 0.03), so the plumbing is sound; training field loss plateaued near 0.85. The original locked panels were never read; the ladder was stopped on development evidence (a recorded deviation from the registered stopping rule).

= Where is the loss? Reading is mostly not it

Lineage d1: 160 routing and 160 ledger worlds from structural groups and effective prompts disjoint from every earlier panel, rendered in three wordings plus reordered evidence, with matched single-fact edits and gold fact spans. Two taps on identical token ids (post-final-norm, and the residual after block 12, preselected), the same standardisation and readout budget everywhere, group-bootstrap intervals, label-shuffle and majority controls.

#figure(image("fig-probe.png", width: 100%),
  caption: [Held-out per-field accuracy of small readouts of the starting facts. \*Aligned cells read gold fact spans and are analyst controls, never model inputs. Mid minus final, blind: +3.0 points for routing (below the +20 bar) and +32.1 for ledger (group-bootstrap interval +29.7 to +34.5). Final-tap parity with the production forward is within bf16 batch noise (max abs 0.5–0.75).])

So the routing start node is blindly readable from both banks (95.7%, 98.8%), and ledger facts are present in the final bank when addressed (99.2% aligned) but are hard to read blindly there (4.9% full vector) while the middle bank reads them (98.6%). *We withdraw our earlier statement that the bank cannot support entity extraction.* That statement fitted the failed modules but not the probes; whether per-dimension standardisation alone would have rescued the modules was not tested. The probe covers only the start node and starting ledger facts; whether edges and operations are readable is untested.

= Clean-interface execution and a contractive repair

To separate state update from reading, a typed verified starting state and typed operations feed one compact shared transition whose own state vector is the only state carried; references create labels and score outputs but never apply a transition. Training uses one to three steps with per-step supervision; evaluation uses unseen six-step programs and a 7–8 step stress slice. The criterion was locked before fitting: step one at least 80% (routing) and 50% (ledger full state), a positive retained-state advantage over a same-work reset, and at least 50% six-step complete state.

#figure(image("fig-execution.png", width: 100%),
  caption: [Complete-state accuracy by step (shaded: trained depths). Left: routing, 300 fresh cases in 300 groups; the repaired transition (LayerNorm on the state plus training-time state noise 0.3, chosen on 120 separate development cases from a frozen five-configuration grid) holds 98.7% at six steps and 98–100% at 7–8; retained-state advantage +75.0 points (lower bound +70.0). Right: the d1 ledger executor (small training pool) fails at exact total arithmetic after one operation.])

Routing is a pointer lookup and a contractive state keeps it exact beyond its training depth. Counterfactual handoff on the clean arm: the state after a three-operation prefix is serialised to bytes and a new episode receives only those bytes and the suffix. Routing (44 valid pairs): restore 100% own, swap 100% to the donor, reset 43%; restore beats reset by +56.8 points (lower bound +40.9). Single-slot mapping found no signal (the state is distributed), so partial-slot interventions are null controls, not a localisation result.

= Hidden-history memory (lineage m1)

Fixture, reproduced with both independent references: one bolt at \$2, other lines empty; prefix A adds a persistent 10% total discount, prefix B 20%. Both leave stocks [1,0,0], prices [2,3,2] and a \$1 visible total; the identical suffix receives two bolts and the totals are \$5 and \$4. A fresh panel (frozen before any model touched it; amendment A6) has 150 depth-3 pairs (24 groups; the group space of three-operation hidden-policy programs is small) and 200 six-operation pairs (188 groups) with balanced edits (percentage, discount versus fee, order of two total operations), a visibly-different control, a no-effect control, an unseen-percentage panel (15%), relabelling and 300 six-operation cases. Every rendition states the persistence rule; suffix inputs and text are asserted identical within every pair. The executor has an explicit ordered pending-policy queue in a fixed-size state, typed inputs, and no reference in its transition. Arm B adds floor-sensitive small-value cases to training (the one registered repair).

#figure(image("fig-memory.png", width: 100%),
  caption: [Left: complete-state accuracy on six-operation cases (fits stop at three operations). Right: both answers correct on depth-3 hidden-policy pairs. Boundary reset replaces the state by an encoding of the visible stocks and prices; snapshot-only decodes the boundary state without the suffix.])

#figure(
  table(columns: 4, stroke: none, inset: 4pt, rule,
    [*Result (arm B, test panels, scored once)*], [*Value*], [*Bar*], [*Met*], rule,
    [hp3 complete-pair success], [24.7% (arm A 11.3%)], [60%], [no],
    [hp3 normal minus boundary reset, group-paired], [+24.7 pts, lower bound +17.5], [> 0], [yes],
    [hp3 directional swaps], [51.3% / 44.0%], [60% each], [no],
    [hp6 complete-pair success], [1.5%], [60%], [no],
    [six-operation complete state], [20.7% (lower bound 16.2%)], [50%], [no],
    [unseen 15% percentage, pair success], [11%], [-], [-], rule),
  caption: [Registered memory bars. Controls: visibly-different pairs 28%, no-effect pairs 97% (the answer correctly does not change).])

The state does carry the hidden policy: the decoded policy differs between the two members in 100% of depth-3 pairs, policy types are 100% exact (percentage error about 1.3 points against 5–10 point edit gaps), and a boundary reset or a snapshot-only arm loses every pair. The registered memory claim is nevertheless not earned. After the suffix the subtotal is exact only 59–84% of the time on dev pairs and, given the right subtotal, the folded total is wrong 29–54% of the time. Complete-state accuracy falls 99, 91, 77, 58, 36, 21% over six steps, and the first failing operations are overwhelmingly line operations that change the subtotal (receive, ship, reprice), not total-level ones.

= Qwen's native recurrent state (lineage n1)

Qwen3.5-0.8B is a hybrid: 18 of its 24 layers are Gated DeltaNet (GDN) layers with a fixed-size recurrent state (18.6 MB per sequence here) and 6 are full attention with a KV cache that grows with the prefix. Registration amendments A7 and A8 were frozen before each stage; the lineage had its own budget (about 4.0 charged GPU-hours in total). The Base is never modified.

*Latent serial depth.* On routing with a few-shot prompt, Base answers 81, 51, 44, 33, 25% for one to five moves (chance 12.5%); writing the route as a trace gives 88, 87, 72, 67, 53%. Linear probes on the residual stream (held-out groups) show the copied start station is decodable (80–100%) at every layer, but the station *after* a prefix is never decodable at the boundary or at the end of the moves sentence (at most 40%); the final answer becomes decodable only at the answer position, from layer 11 (one move) or 15 (two moves), which are full-attention layers. Base computes on demand through attention; it does not keep a running state while reading.

#figure(image("fig-n1-depth.png", width: 100%),
  caption: [Left: Base routing accuracy against route length, answer-only versus a written trace. Right: probe accuracy by layer for the final answer at the answer position (solid) and for the current station at the prefix boundary (dashed).])

*Which part of the cache carries a fact across a boundary.* The caches after a prefix are serialised (per GDN layer a conv state and a recurrent state; per attention layer K and V) and the suffix is fed as new tokens only. For exact 4-digit recall with 3 to 24 units (59–60 valid pairs each): full cache 100%, attention KV alone 93–100% (donor KV swap follows 93–100%), the fixed-size GDN state alone *0%* at every size (outputs parse at 100%, per-digit match 10% = chance), and a donor GDN swap 0% on every group of three GDN layers. Routing could not test this (only 3 of 200 pairs were valid because Base does not use the prefix in that format).

*Training the native state to carry.* The objective runs the prefix, keeps only the 18 GDN states, gives the suffix an empty KV cache, and minimises answer cross-entropy through the carried state: LoRA rank 16 on every projection (9,338,880 parameters), learning rate 1e-5, an adaptive curriculum from one unit and one digit up to twelve units, a filler line after the facts so none sits in the 3-token convolution window, no exemplars. The first two attempts (learning rates 3e-4 and 1e-4) destroyed the base model (ordinary QA 46% to 2%) and were repaired once after two short diagnostics (recorded in A8.1).

#figure(image("fig-n1-carry.png", width: 100%),
  caption: [Left: Base, recall after a boundary by carried cache part (60 pairs per size, exemplar format). Right: GDN-state-only recall of the fine-tuned model against updates, for 3, 6, 12 and an unseen 24 units (40 pairs per cell).])

#figure(
  table(columns: 6, stroke: none, inset: 4pt, rule,
    [*Updates*], [*3 units*], [*6 units*], [*12 units*], [*24 units (unseen)*], [*Ordinary QA*], rule,
    [Base], [0%], [0%], [0%], [0%], [46.3%],
    [2,000], [72%], [39%], [6%], [0%], [56.1%],
    [3,000], [94%], [70%], [29%], [4%], [58.5%],
    [4,000], [99%], [86%], [45%], [14%], [61.0%],
    [5,000], [100%], [91%], [51%], [7%], [63.4%], rule),
  caption: [GDN-state-only exact-code recall on fresh worlds (80 members per cell; Wilson 95% interval at 5,000 updates: 95–100, 83–96, 40–62, 3–15). The donor-state swap follows the donor in exactly the same proportion as the own state is correct; the label-shuffle control with the same recipe scores 0% at every size.])

Against the registered bars: GDN-only at least 80% and donor-follow at least 80% at six units are met (91%), the shuffle control is at 0%, and ordinary QA is preserved. The bar of 50% at an unseen 24 units is not met (7%): capacity did not extrapolate beyond the trained sizes. Full-cache recall of the tuned model is within five points of Base's 100% at three and six units (100%, 95%) but not at twelve or twenty-four (78%, 56%): making the compact state carry costs some ability to use the full cache. The result shows that the information is present in the native state for readout once trained, that a small LoRA is enough to make it carry causally, and that the capacity is on the order of a handful of facts at near-perfect accuracy after 5,000 updates. It does not show a capacity limit (the larger sizes were still improving), a computed state (routing, hidden policy), natural multi-turn use, or longer prefixes.

= Threats to validity and corrections

- *Synthetic and typed.* Every positive result uses synthetic tasks and typed inputs (edge tables, operations). Nothing here shows that natural-language input would work, and no integrated reader, bridge, termination target or Base comparison was run in m1.
- *Confounded repair attribution.* The m1 executor differs from the d1 ledger executor in data volume (60,000 episodes per depth against 2,200), MLP size, 1,000-class total and subtotal heads, value encoding, subtotal supervision and state noise. That the d1 ledger step-one failure did not recur (99% exact total) is real, but which change mattered is untested; data volume is a leading candidate, not an established cause.
- *Depth comparison diluted.* In the depth-3 pairs 106 of 150 have a one-operation suffix, where "first operation only" is the same computation as "normal". The reported depth effect (+1.3 points, lower bound −7.5) is therefore uninformative; on the 44 pairs with a two-operation suffix it is +4.6 points.
- *Directional swap is not independent.* With an identical suffix a swap is the other member's normal run; it tests state consistency, not a separate mechanism.
- *Small, clustered samples.* The depth-3 panel has 24 groups; the routing handoff has 44 pairs; one seed per arm. Model selection for the routing repair used five configurations on development cases, then one fresh read.
- *Repair mining empty.* The mined hidden-policy training pairs were nearly empty (6) because every group that can form them is held out; the arm B gain comes from floor-sensitive small-value cases.
- *Unverified mechanism claims.* That the queue at six operations fails because slots four to six are never trained is a hypothesis, not an ablation.
- *Native-state study.* One task (associative recall of random digits), one seed, 40 pairs per training-eval cell, greedy decoding, a lenient ordinary-QA metric (substring containment, which rose from 46% to 63%). The no-exemplar Base baseline (100% full cache, KV-only 79, 78, 55, 24%, GDN-only 0%) is the right comparison for the tuned arm. A first norm-matched noise control collapsed every output and was replaced by a weaker shuffled-displacement control. The continuation from 3,000 to 5,000 updates restarted the curriculum stage, and the training allowance of 9,500 s was overrun (11,276 s in the stage) inside the lineage ceiling.
- *Process.* Several runs were lost to our own bugs (a host-memory swap stop, a signature rename, an undersized set); all were charged. Earlier summaries that this bank "cannot support entity extraction", and that the ledger bottleneck was "data scale", were stated too strongly and are corrected above.

= What this changes, and what we recommend

The idea that a shared transition over a carried state can compose and survive a boundary is not refuted for a bolt-on module: it works for pointer-lookup routing with contractive dynamics, and a compact state holds a hidden pending policy. It is not shown to be useful there: the module never beat Base, and exact arithmetic over several operations is the binding failure. The native-state study is more informative. Base's own fixed-size state does not carry facts across a boundary, all carry is in the attention KV, and a small fine-tune makes the compact state carry causally at a modest cost. That reframes the architectural decision: instead of adding a state, train and measure the one the model has. Recommended next, in order: (1) a *computed* state (routing and the hidden-policy pairs) with a mixed objective so full-cache ability is kept; (2) capacity and scaling (more units, longer prefixes, bytes of GDN state versus KV and where the compact state becomes the cheaper carrier); (3) real multi-turn text against full-history and suffix-only Base arms, then the retrofitted-recurrence baselines.

= Reproduction and cost

`docs/LOOPQWEN_V3_RESULTS.md`, `docs/LOOPQWEN_V3_DIAGNOSTIC.md`, `docs/LOOPQWEN_V3_MEMORY.md` and `docs/LOOPQWEN_N1_NATIVE_STATE.md` hold the commands, receipts and per-case records (`docs/measurements/loopqwen-v3/`). Figures regenerate with `python -m scripts.paper_v3_figures` and `python -m scripts.paper_n1_figures`. Costs: d1 1,016 s and m1 397 s of their authorised windows; mechanism 4,330 of 7,200; v3 native attempts 4,865 of 28,800 worker-seconds; lineage n1 (own ledger) 14,544 s (measurement 3,268, training 11,276).
