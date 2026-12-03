#set document(title: "Exact-code recall through a trained recurrent-state interface in Qwen3.5-0.8B", author: "LoopQwen-MLX", date: datetime(year: 2026, month: 12, day: 2))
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
#text(size: 14pt)[Exact-code recall through a trained recurrent-state interface in Qwen3.5-0.8B]
#parbreak()
Research draft · 2 December 2026 · Native Apple MLX (arm64 Metal), M3 Pro 18 GiB · LoopQwen-MLX. Rendered with the repository-pinned Python `typst` 0.15.2. Negative and mixed results on synthetic tasks; not a claim about general language ability.

#block(inset: 8pt, fill: luma(245), radius: 3pt)[
*Abstract.* Can a low-rank adapter make a hybrid language model recover a fact after discarding the prefix attention cache? We cross the weights that write and read Qwen3.5-0.8B-Base’s native recurrent state. On 24 new pairs of six-fact histories, the 5,000-update adapter generated the correct four-digit code in 41/48 cases with both halves tuned. Untouched Base and both crossed interfaces recovered 0/48. Despite zero exact outputs, the tuned reader gave the correct code higher forced probability than the edited alternative with a Base-written state (mean log odds +1.44, pair-bootstrap 95% interval +0.79 to +2.22). When the attention cache and recurrent state disagreed, Base followed the attention-side code 48/48 times. The tuned checkpoint followed it once, gave the recurrent-side code 22 times and produced neither code 25 times. These results identify a learned writer–reader interface for this synthetic recall task in one checkpoint. On a separate length-by-load grid, tuned GDN recovered 18/32 codes. Saving 2–16 KiB of input IDs and replaying them recovered 29/32, matching the full tuned cache with higher latency. A task-specific keyed store recovered 32/32 in 52–205 bytes. A full-history policy comprehension gate failed, leaving computed rule use open. A matched memory-training pilot paused before its registered horizon and confirmation read. On an independent full-document routing pilot the trained two-visit model scored 41/60 against 43/60 for its faster trained single-visit twin and 22/60 for Base.
]

= Introduction

Qwen3.5-0.8B-Base mixes six attention layers with eighteen gated-delta recurrent layers. Each prefix therefore leaves two possible sources of evidence for the next token. We ask which weights must change for an adapter to retrieve a code after the prefix attention keys and values (KV) are discarded. We next put the two channels in conflict and price alternative ways to serve the same queries. The frozen Base uses revision `dc7cdfe2…`. All model computation runs on native Apple MLX. The adapter has 9,338,880 trainable parameters, covering the projections used in the original n1 study.

= Related work

Afendulev et al. independently compare isolated attention and recurrent channels and cross the channels from different contexts. Their experiments establish direct precedent for our cache interventions. Our experiment additionally crosses the weights used to write and read the recurrent snapshot. #link("https://aclanthology.org/2026.findings-emnlp.2061/")[Findings of EMNLP 2026] · #link("https://github.com/kirillTerra/split-prefill/tree/22de30d112c43f132ace0f6ac756acc022bdd5a6")[Split-prefill code].

For matched compute, Sukthanker and Cameron compare a same-parameter twin and the best unlooped setting within a FLOP budget in separate tables. Wall time and actual answer delivery require their own measurements. The damped-LoRA comparison by Berghaus et al. uses a typed-decision architecture, Von. Shin studies quantization of both caches in hybrid models. Here the supported 4-bit comparator quantizes attention KV alone. #link("https://arxiv.org/html/2610.42030v1")[No Free Loop, Tables 2–3] · #link("https://arxiv.org/pdf/2611.07736")[RELOAD, Table 11] · #link("https://arxiv.org/abs/2611.38968")[Joint cache quantization].

= Crossing the native writer and reader

We froze a fresh paired manifest, crossed Base and n1 weights at the prefix boundary, discarded all six prefix KV caches and restarted suffix positions at zero. New scoring requires the whole generated line to contain exactly one four-digit code. All pairs contribute, including malformed outputs. Shards retain the prompt identity, output IDs, termination, decoded text and both teacher-forced answer scores. Counterfactual partners share a suffix; intervals resample complete worlds.

#figure(image("fig-native-handoff.png", width: 100%),
 caption: [Correct codes / all members. Columns identify the model that reads the suffix. Rows identify the model that wrote the recurrent snapshot. Rebuild with `python -m scripts.native_handoff_report` from the A10 manifest (3c6a5896…) and group shards for adapter 643e56d8….])

The six-fact gain over untouched Base was 85.4 points (pair-bootstrap 95% interval 72.9–95.8). On 12 fresh replication worlds, tuned→tuned recovered 22/24 while all other interfaces recovered zero. Under conflicting channels, the tuned model selected the GDN code in 10/24 cases and neither in 14/24. The mean forced log probability of the KV-side code minus the GDN-side code changed from +12.86 to −13.50 on the primary panel and from +13.49 to −13.25 on replication. On the primary panel, moving only the recurrent matrices yielded 21 donor answers, moving only the convolution buffers preserved 46/48 own answers, and the untouched-unit control stayed at 47/48. The full 24-fact stress result missed the 50% extrapolation target.

The Base-written state still affected forced choice. With the tuned reader the mean log probability of the correct code minus the edited alternative was +1.44 nats (95% interval +0.79 to +2.22) and +0.93 (+0.45 to +1.47) on replication. The tuned writer with the Base reader gave +1.06 and +1.45. Matched tuned weights gave +26.59 and +25.91. Providing both candidate answers for scoring reveals a weaker signal than unaided exact generation requires.

A fresh diagnostic on eight six-fact worlds in both directions compared free answers with a fixed, approximate candidate search. The recurrent donor was the free answer in 3/16 cases. Ten outputs were third codes and three failed the grammar. The donor outranked KV in 14/16 cases and ranked first in 13/16 searches across 135 of 9,000 legal codes. Among the ten valid third codes, nine first diverged at the same digit that unrestricted teacher forcing missed. No candidates entered free decoding. Conflicting channels supply two source values without a designated correct answer. The complete competing scores and token outputs are in `docs/measurements/paired-successor/conflict`.

= Cost of preserving the same facts

Sixteen histories cross 3 or 12 live facts with 512, 1,024, 2,048 or 4,096 prefix tokens. Each cell contains one world and a counterfactual edit, with a near and a far query on each saved history. Two warm rounds repeat the same requests. The recurrent state occupies 19,537,920 tensor bytes. The full-precision KV payload grows by 12,288 bytes per token. Equal-byte KV retains a tail at its original absolute positions. The keyed store parses explicit Unit records from the input and charges extraction and retrieval.

#figure(image("fig-serving.png", width: 100%), caption: [Strict accuracy by prefix length, serialized history bytes and latency on the tuned model. Each point represents four distinct answers. Latency charges half of shared ingestion and save plus one load and complete answer for two requests. Curves connect increasing lengths. Rebuild with `python -m scripts.native_cost_report` from the A11 serving manifest (d40f0a25…), per-history shards and n1 adapter (643e56d8…).])

On the 32 distinct requests, full, GDN, KV, equal-byte KV, 4-bit KV plus GDN, empty, exact replay, and keyed lookup gave 32/0/5/4/32/0/32/32 correct for Base and 29/18/15/7/28/0/29/32 for tuned weights. Median seconds per query across cells for tuned GDN, full, replay and keyed lookup were 0.466, 0.475, 0.803 and 0.00055. At 4,096 tokens with three facts the recurrent handoff answered 4/4 in 1.055 seconds per query and exact replay answered 4/4 in 2.025. With twelve live facts at the same distance, GDN scored 0/4 and replay 4/4. The keyed alternative was smaller, faster and accurate throughout this explicit-record task. One structural world per cell limits generalization.

= Gates for learned rules and matched training

Two independent references agreed on the work-order task, in which a new event selects HOLD or RELEASE from a persistent rule across a shift change. Full-history Base produced 0/64 strict answers and 0/32 complete counterfactual pairs on development. Every output ended in a period. Accepting that period post hoc gave 28/64 and 4/32 pairs. A lexical overlap control gave 48/64 and 16/32. The 60% complete-pair comprehension gate missed. A learned policy handoff, natural shift-note transfer and native K2 versus K1 on verified computed memory remain open.

The paired full-cache and mixed-carry training probe used identical initialized rank-16 adapters, exact-length episodes and a global-step curriculum. Two independent next updates from identical tensors on the fast native path yielded different gradients. Fixed-order gated-delta operations and reference attention backward reproduced an entire real update across a fresh-process restart. Stage-specific timings from twelve updates per arm imply 11.11 hours for 5,000 updates each, exceeding the six-hour all-in ceiling before evaluation. The pilot, three-seed extension and ordinary retention assessment were deferred. One-seed world bootstrap intervals in this study measure sensitivity to worlds with the same adapter.

A prospective successor retained exact restoration of saved optimizer and adapter tensors, RNG inputs, episode IDs and immediate predictions, while measuring native trajectory variation. Two uninterrupted continuations and a restarted continuation agreed on all 32 development decodes at update twelve. At the owner's request, the production fit paused with 1,850 mixed-carry updates and 1,750 full-cache-twin updates. The latest common release contains independent 1,750-update adapters (bbdc26cc… and 5b4f46e5…), each exposed to the same 7,000 training episodes. At step 1,000 both scored 4/4 under full cache and 0/4 under recurrent-only handoff on a development slice. Six-fact training starts at step 1,501. The locked six-fact primary and ordinary-retention panels remained unopened, so no candidate-minus-twin acquisition or retention conclusion follows. The paired line consumed 2,744.80 native worker-seconds, including the final interrupted invocation. The stored optimizer generations permit exact continuation on the original Mac.

= Recurrent depth on a fully visible route

A separate pilot supplied the entire conditional graph, start station and moves in one document. Three moves passed development comprehension with headroom. A matched K1 twin and damped K2 candidate trained 1,556,480 adapter parameters on layers 12–15 for 300 identical updates. Each repeated layer owned its cache, convolution and recurrent state at the corresponding token positions. Both fits started from identical tensors. Full-head K1 parity held with the trained adapter. Each test graph or move-order edit received the same three mode-specific demonstrations across models.

#figure(image("fig-paired-routing.png", width: 100%), caption: [Strict terminal station on 60 three-move queries in 48 groups, 30 unseen four-move queries and 30 held-out-wording queries. Rebuild with `python -m scripts.paper_successor_figures routing` from `docs/measurements/routing-successor/stock-confirmation`, config fd187784… (`research/diagnostics/routing-successor/pilot.json`) and released K1/K2 adapters 08932165… and 3dd868c1….])

On three-move answer-only queries Base solved 22/60, K1 43/60 and K2 41/60. K2 minus K1 was −3.3 points (group-paired 95% interval −11.9 to +4.8). The K2-trained weights scored 43/60 with one ordinary visit, giving a within-adapter change of −3.3 (−10.2 to +3.1) with both damped visits. K1 finished all 60 direct answers within K2's item-level deadlines, totaling 23.84 seconds versus 28.54. None of the K1 traces finished by those deadlines. With complete traces K1 and K2 solved 37 and 42 endpoints, including 19 and 29 fully correct paths respectively. Both direct models emitted four tokens on average and neither hit the output cap. These observations close the predeclared depth advancement gate on this seed.

= Earlier external-module studies

== Setup and harness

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

Qwen3.5-0.8B is a hybrid: 18 of its 24 layers are Gated DeltaNet (GDN) layers with a fixed-size recurrent state (18.6 MiB per sequence here) and 6 are full attention with a KV cache that grows with the prefix. Registration amendments A7 and A8 were frozen before each stage; the lineage had its own budget (about 4.0 charged GPU-hours in total). The Base is never modified.

*Latent serial depth.* On routing with a few-shot prompt, Base answers 81, 51, 44, 33, 25% for one to five moves (chance 12.5%); writing the route as a trace gives 88, 87, 72, 67, 53%. Linear probes on the residual stream (held-out groups) show the copied start station is decodable (80–100%) at every layer, but the station *after* a prefix has linear readout accuracy at most 40% at the boundary or the end of the moves sentence; the final answer becomes decodable only at the answer position, from layer 11 (one move) or 15 (two moves), which are full-attention layers. The probes constrain linear accessibility at the measured positions.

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
  caption: [GDN-state-only exact-code recall on a fixed development panel (80 members per cell; historical member-level Wilson 95% interval at 5,000 updates: 95–100, 83–96, 40–62, 3–15). The full donor-GDN predictions reuse the own-GDN inputs in reversed pair order; the label-shuffle control with the same recipe scores 0% at every size.])

Against the registered bars: GDN-only at least 80% and donor-follow at least 80% at six units are met (91%), the shuffle control is at 0%, and the historical substring-QA guard passed. The bar of 50% at an unseen 24 units is not met (7%): capacity did not extrapolate beyond the trained sizes. Full-cache recall of the tuned model is within five points of Base's 100% at three and six units (100%, 95%) but not at twelve or twenty-four (78%, 56%): making the compact state carry costs some ability to use the full cache. The result shows that the information is present in the native state for readout once trained, that a small LoRA is enough to make it carry causally, and that the capacity is on the order of a handful of facts at near-perfect accuracy after 5,000 updates. It does not show a capacity limit (the larger sizes were still improving), a computed state (routing, hidden policy), natural multi-turn use, or longer prefixes.

= Threats to validity and corrections

- *Synthetic and typed.* All positive results concern synthetic tasks. The earlier executors consume typed edge tables and operations. The native handoff uses tokenized Unit records. Nothing here shows that natural-language input would work, and no integrated reader, bridge, termination target or Base comparison was run in m1.
- *Confounded repair attribution.* The m1 executor differs from the d1 ledger executor in data volume (60,000 episodes per depth against 2,200), MLP size, 1,000-class total and subtotal heads, value encoding, subtotal supervision and state noise. That the d1 ledger step-one failure did not recur (99% exact total) is real, but which change mattered is untested; data volume is a leading candidate, not an established cause.
- *Depth comparison diluted.* In the depth-3 pairs 106 of 150 have a one-operation suffix, where "first operation only" is the same computation as "normal". The reported depth effect (+1.3 points, lower bound −7.5) is therefore uninformative; on the 44 pairs with a two-operation suffix it is +4.6 points.
- *Directional swap is not independent.* With an identical suffix a swap is the other member's normal run; it tests state consistency, not a separate mechanism.
- *Small, clustered samples.* The depth-3 panel has 24 groups; the routing handoff has 44 pairs; one seed per arm. Model selection for the routing repair used five configurations on development cases, then one fresh read.
- *Repair mining empty.* The mined hidden-policy training pairs were nearly empty (6) because every group that can form them is held out; the arm B gain comes from floor-sensitive small-value cases.
- *Unverified mechanism claims.* That the queue at six operations fails because slots four to six are never trained is a hypothesis, not an ablation.
- *Native-state study.* One task (associative recall of random digits), one seed, 40 pairs per training-eval cell, greedy decoding, a lenient ordinary-QA metric (substring containment, which rose from 46% to 63%). The no-exemplar Base baseline (100% full cache, KV-only 79, 78, 55, 24%, GDN-only 0%) is the right comparison for the tuned arm. A first norm-matched noise control collapsed every output and was replaced by a weaker shuffled-displacement control. The continuation from 3,000 to 5,000 updates restarted the curriculum stage, and the training allowance of 9,500 s was overrun (11,276 s in the stage) inside the lineage ceiling.
- *Process.* Several runs were lost to our own bugs (a host-memory swap stop, a signature rename, an undersized set); all were charged. Earlier summaries that this bank "cannot support entity extraction", and that the ledger bottleneck was "data scale", were stated too strongly and are corrected above.

= Conclusion

One trained checkpoint can recover an exact fact through its native recurrent state after dropping prefix KV. Both weight changes were needed for reliable free generation, while crossed weights retained a detectable forced-choice signal. Edit conflicts changed which channel the decoder favored. On the explicit-code workload a keyed store answered every request, and token replay preserved full-cache accuracy at higher latency. Applying an unseen event to a carried rule, ordinary retention and a benefit from additional recurrent depth still require direct evidence.

= Reproduction and cost

`docs/LOOPQWEN_V3_RESULTS.md`, `docs/LOOPQWEN_V3_DIAGNOSTIC.md`, `docs/LOOPQWEN_V3_MEMORY.md` and `docs/LOOPQWEN_N1_NATIVE_STATE.md` hold the commands, receipts and per-case records (`docs/measurements/loopqwen-v3/`). Figures regenerate with `python -m scripts.paper_v3_figures` and `python -m scripts.paper_n1_figures`. Costs: d1 1,016 s and m1 397 s of their authorised windows; mechanism 4,330 of 7,200; v3 native attempts 4,865 of 28,800 worker-seconds; lineage n1 (own ledger) 14,544 s (measurement 3,268, training 11,276).

The December iteration consumed 1,075.29 native worker-seconds across 22 invocations and peaked at 3.16 GiB of MLX allocation. The intact optimizer generations, timing receipts, exact adapter hash, independent restore, and figure rebuild commands are indexed in `docs/NATIVE_HANDOFF.md`. Historical A9 attempts add 258.74–600.33 seconds of fitting charges.
