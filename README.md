# LoopQwen-MLX

Repeating the learned-update comparison at an independent training order did not reproduce its first-order advantage. The fixed and token-dependent readers delivered **102 and 101 of 224** ordinary answers, versus **104** for untouched Base, and the token-dependent reader finished **0.45 points** below fixed mixing (paired 95% interval −4.02 to +3.12). Both completed **61/116** financial sources; their parent completed 73. Merging the fixed reader's correction into its parent's quantized projection replaced two matrix multiplies with one. That cut installed end-to-end time **27%** at one order with **96 versus 95** answers, and **41%** at the other, where the accuracy bound missed by **0.13 points**. Neither the mechanism nor the packing gate replicated across both orders. [Two-order results and packing](docs/GENERALIST.md#can-the-fixed-correction-be-folded-into-the-parents-adapter)

At the first of two training orders, making the recurrent reader’s learned coefficients depend on the current token rescued eight ordinary answers and spoiled six versus fixed coefficients. The two trained readers delivered **101 and 99 of 224** ordinary answers, versus 104 for untouched Base. They completed **61 and 62 of 116** financial sources. Their starting reader completed 73. All 15 financial sources lost by the input-dependent reader kept the neighboring control correct and failed on the edited question. [Trained releases, costs and source-level evidence](docs/GENERALIST.md#can-the-reader-choose-its-learned-update-for-each-token)

Four locally trained readers each finished 6,144 updates on the same broader source mixture. Full working delivered **102 and 92 of 224** ordinary answers at the two training orders, compact working **94 and 86**, and untouched Base **104**. Ordinary service took 53–107 seconds for the trained readers and 447 seconds for Base. On 116 financial sources requiring four correct answers, the four readers completed **65–70**, their training parent **73**, and Base **zero**. The parent still has the highest measured combined content count, **173/340 in 180.47 seconds**. All four new readers missed the broad promotion threshold. Matching Base to eight-bit precision gave **105/340 in 528.39 seconds**, including 105 ordinary answers and zero complete financial sources. [Paired results and independent writing review](docs/GENERALIST.md#training-the-generalist-on-a-broader-source-mixture)

Checking a second sampled answer moved untouched Base from **104 to 117 of 224** ordinary passes in **1,025 seconds** versus 447 for one attempt. Eleven net gains came from choosing a usable completion. The same service moved the two trained compact readers from **94 to 90** and **86 to 85**. The saved candidates contained only four and seven possible rescues. [Paired results](docs/GENERALIST.md#what-can-a-second-sample-rescue) · [Installed work-order demonstration](docs/GENERALIST.md#installed-work-order-revision)

Teaching the recurrent reader to locate a number in its source improved operand selection during training at both orders. On 64 ordinary numerical requests, it rescued two answers at one order and spoiled two at the other. The mean change was **0.00 points** (source-paired 95% interval −2.34 to +2.34). Across seven domains the four readers ran in **197–217 seconds** versus **447** for untouched Base, while delivering **80–88 of 224** answers on the content screen versus **104** for Base. [Training releases, comparison and stopping decision](docs/GENERALIST.md#teaching-the-free-decoder-to-select-source-operands)

On 32 unfamiliar clearance schedules, none of the five neural readers answered all six questions about a deadline edit and its neighboring control. The installed executable reader solved **32/32** after removing the source, using **14,122 bytes** for all 64 revisions and **6.75 seconds** for the full fresh-process run. A separate hand-authored example changes a 10:05 submission from NO to YES and preserves the adjacent 15:30 deadline. [Run the two-minute installed demo](docs/GENERALIST.md#replaying-a-clearance-edit-in-an-installed-process)

Teaching two readers to preserve their parent’s verified decisions produced opposite results on revised financial sources. The first reader completed **63/116 versus 57** for its matched control. The second completed **66/116 versus 71**. Across the two training orders the gain was **0.43 points** (source-paired 95% interval −2.59 to +3.45). With surrounding filing text, both readers improved, from 37 and 36 complete sources to **40 and 41 of 64**. At 1,024 tokens, their ordinary content scores were 95 and 91 of 224 versus Base’s 104. [Releases, changed answers, costs and reproduction](docs/GENERALIST.md#preserving-decisions-while-repairing-prose)

Training on technical nonfiction reduced loss on 27 other documentation chapters at both fitted orders. The paired reduction averaged **0.080 nats/token** (95% interval 0.065–0.096). The trained mixed readers completed **149 and 167 of 340** ordinary and financial jobs, versus **150 and 157** for the matched book-only readers and **171** for their pre-repair parent. Both met the prose margins and missed the action-preservation gate. At 1,024 tokens they delivered 93 and 96 exact ordinary answers versus Base’s 56, while the broader content screen counted 93 and 97 versus Base’s 104. [Two-order experiment, releases and individual decisions](docs/GENERALIST.md#technical-document-and-book-rehearsal-at-two-training-orders)

On 32 revisions of real financial exhibits, the trained 0.8B reader with thinking and a calculator solved **24/32 in 24.30 seconds**. A local four-bit 4B reader with a documented calculator interface solved **24/32 in 117.61 seconds**. Each solved six sources the other missed. At identical 4B weights, explaining the calculator increased complete jobs from 11 to 24. Each job required correct answers to both questions under both editions. These are open development sources. [Paired results, failure cases and installed reproduction](docs/GENERALIST.md#an-installed-calculator-for-the-direct-answer-reader)

Two new matched continuations each completed **41/64 revised FinQA source pages with the surrounding filing text**, up from 34 for their shared parent. Training on the entire filing cost 774 worker seconds versus 314 for training on its table. It rescued four companies and spoiled four against its twin. The table-trained reader equaled its parent’s **171/340** ordinary and financial jobs in 166 seconds. Both new fits exceeded the prose-retention margins. The opposing EOG and Nike outcomes reproduced through the installed CLI. [Paired results, trained releases and installed examples](docs/GENERALIST.md#training-on-filings-and-on-their-tables)

A shared program reader trained on verified corrections and ordinary answers completed **171 of 340 jobs in 174 seconds**, versus **156 in 318 seconds** for its program parent. An independently reordered fit completed **157 in 169 seconds**. Both sped up ordinary service. The second fit lost 11 complete TAT-QA groups relative to the parent and exceeded the registered book-loss margin. The financial specialist and grounded revision cache remain available. [Both releases, paired decisions and installed commands](docs/GENERALIST.md#rehearsing-ordinary-answers-in-the-executable-reader)

Training the 0.8B reader to emit an executable calculation solved **44/64 complete FinQA companies and 27/52 TAT-QA tables**. Its matched scalar twin solved 5 and 17, and untouched Base solved zero on both. The program reader lost 12 exact answers against its parent on 224 ordinary requests and took 81.55 seconds longer. The preference reader remains the general release. [Trained releases, paired results and installed failure](docs/GENERALIST.md#learning-to-commit-a-calculation)

An installed consumer reused saved calculations on **94/116 amended arithmetic requests**. It finished 50/64 and 33/52 complete groups, compared with 48 and 32 using fresh grounded reads throughout. Two individual answers regressed. On the installed 12-source panels, amended-request wall time fell **77% on FinQA and 69% on TAT-QA** with identical complete-group counts. [Saved artifacts, failure cases and CLI commands](docs/GENERALIST.md#reusing-a-grounded-calculation-after-a-source-amendment) The extended grounded-training fit delivered 90/224 ordinary exact at both allowances and missed the matched quality threshold. [Stage decision](docs/GENERALIST.md#extending-source-grounded-intermediate-supervision)

A locally trained reader wrote calculations that executed to the correct value on 64 of 128 original and revised report questions. Checking its operands against the source and falling back to retrieval solved **33/64 complete companies**, versus **25/64** for retrieval alone. The combined replay took 41.55 seconds versus about 0.14 seconds for retrieval across 256 requests. On the ordinary seven-domain panel both preference seeds kept their original exact scores. [Native programs, paired errors and costs](docs/GENERALIST.md#when-the-preference-reader-writes-a-usable-calculation)

Two matched 2,048-update readers each delivered **88/224 exact**. The reader trained on final answers served the workload in **84.35 seconds**. The reader also trained on intermediate reasoning took **161.58 seconds**, rescuing 20 answers and spoiling 20 relative to its twin. Untouched Base scored 19 in 280.16 seconds. Neither fit met the all-domain quality gate. [Comparison, longer allowance and cost figure](docs/GENERALIST.md#price-of-extending-both-matched-objectives)

A third shared reader trained on source-supported intermediate steps delivered **92/224 exact in 108.69 seconds**, versus **85/224** for each matched training control and **19/224** for untouched Base. Its seven-answer gain over each control missed the registered five-point threshold. [Trained release, paired intervals and counterexamples](docs/GENERALIST.md#source-grounded-supervision-at-matched-exposure) The two controls delivered 89 and 85 at the longer allowance, versus 56 for Base. [Long-budget comparison](docs/GENERALIST.md#matched-reasoning-and-answer-training-at-512-updates)

The installed worked-example reader now answers both edited and stable requests on **25/64 FinQA companies** and **14/52 TAT-QA tables**, up from 10 and 6 with the same 100 KiB index. [Changed decisions, costs and reproducible demo](docs/GENERALIST.md#choosing-a-worked-program-from-public-table-headings)

With direct prompts the four-bit 4B instruction model delivered **79 exact and 132 screened in 515.01 seconds**. The trained 0.8B preference reader delivered **89 exact and 107 screened in 124.13 seconds** on the same prompts. Across 32 writing requests, a substantive review counted 18 complete products for the 4B reader, five for the preference student and five for Base. [Writing grades](docs/GENERALIST.md#what-the-direct-readers-actually-wrote) · [Practical deployment frontier](docs/GENERALIST.md#practical-readers-with-a-direct-answer-budget)

The 2,048-update preference release delivered **97/224** exact development answers in **132.0 seconds**, versus **19/224 in 280.2 seconds** for untouched Base. Six domains improved and financial reports tied. The paired gain was 34.82 percentage points (95% interval 29.02 to 40.63). Both prose-loss margins passed. The separate content screen favored the student 111 to 53 overall, with a one-answer loss on financial reports that exceeds the registered per-domain tolerance. On an original room-scheduling problem the installed student gave 30 minutes per speaker with both visits and 7.5 with one. Base correctly gave 15. Held-source transfer remains gated on the registered development criteria. [Results, costs and recovery](docs/GENERALIST.md#continuing-preference-training-to-2048-updates)

An independently fitted preference reader delivered **98/224 exact in 127.58 seconds** at the same allowance. It improved six domains over Base and lost one financial report (2/32 versus 3/32). Across the two fits, the exact gain was 35.04 points (source-paired 95% interval 29.69 to 40.40). At 1,024 tokens the replica delivered 100 exact and 112 screened versus Base’s 56 and 104. The two-seed long-budget content interval still crossed zero. Serving the replica with one visit gave the same 98 exact in 120.74 seconds, with two rescues and two spoils when the extra visit was enabled. [Independent fit, company clustering and paired answers](docs/GENERALIST.md#independent-preference-fit)

Matching the two 512-update fits on examples, initialization and vocabulary projections gave **85/224 exact for each**. Supervising intermediate reasoning rescued 27 answers and spoiled 27. It helped five domains and cost 169.25 seconds per workload against 91.02 for answer-only supervision. [Matched training outcomes](docs/GENERALIST.md#matched-reasoning-and-answer-training-at-512-updates)

The installed reader now compares two saved editions of a researcher's own document. On a new print order, checking its written equation corrected three caps. Every model still missed the amended decision. [CLI and full replies](docs/GENERALIST.md#installed-document-revision-and-arithmetic-delivery)

Using the publisher’s direct-answer template on all 224 requests, the trained reader delivered **89 exact / 107 screened** in 124.1 seconds. Untouched Base delivered **35 / 106** in 184.3 seconds and public four-bit instruction delivered **42 / 95** in 124.2 seconds. The trained reader’s same-template screened advantage over Base was 0.45 points (95% interval −5.80 to 6.70). [Prompt intervention and examples](docs/GENERALIST.md#publisher-direct-answer-template)

A single rank-16 average of two independently trained supervised readers also delivered **97/224**, in **95.5 seconds**. It retained every answer both parents got right and added eight net over the stronger parent (95% interval 0.45 to 7.14 points). It missed all 32 financial reports. [Source-level results and training cost](docs/GENERALIST.md#one-deployed-reader-from-two-independently-trained-updates)

At a common allowance of 1,024 tokens, the same student delivered 97/224 in 183.8 seconds against Base’s 56/224 in 447.3 seconds. The visible-content screen counted 111 versus 104, a gain of 3.13 points with a paired 95% interval of −3.57 to 9.82. On 64 long-budget science and commonsense requests, an audit of the actual endorsed choices counted 46 for the student and 40 for Base. The exact-format scorer counted 45 and 21. Refilling waiting requests at the original allowance cut the student's service time to 82.6 seconds and Base’s to 183.0. The schedule narrowly missed its quality noninferiority margin for both models. [Generalist paper](paper/generalist/generalist.pdf) · [Long-budget and scheduling experiments](docs/GENERALIST.md#longer-reasoning-at-2048-preference-updates)

Reserving the final 64 tokens for an answer raised Base’s content screen from 53/224 to 91/224 and reduced the student’s from 111 to 108. On 28 checked financial reports the student delivered 18 correct calculator returns and copied 13 deliberately inflated returns. Recomputing the supplied program answered all 28 correctly in both conditions. [Answer and tool interventions](docs/GENERALIST.md#reserving-the-last-64-tokens)

On 24 constructed revisions of real service records the preference reader answered all four questions correctly on **20/24** in 11.69 seconds. Untouched Base solved **5/24** at the same 192-token allowance and **19/24** at 1,024 tokens in 83.17 seconds. Keyed lookup and SQLite each solved 24/24. The long-budget model comparison leaves a wide accuracy interval. [All answers and timing](docs/GENERALIST.md#selecting-the-revised-service-record)

Training on paired human answers raised the preference reader from **9/71 to 33/71** complete source pairs. The matched model with an extra wrong-source penalty reached **29/71**. The two new readers delivered two and three complete writing assignments out of 32, against six for the parent. [Matched decisions, ordinary answers and individual reversals](docs/GENERALIST.md#fitting-the-human-answer-and-source-pair-reader)

Earlier releases remain available. The 768-example supervised model delivered 86/224 in 95.5 seconds at four bits and 92/224 in 109.8 seconds at eight bits. The independent seed has now completed the same 3,072-example supervised stage in 1,078.1 seconds. All ten training and precision configurations have now been compared. The 2,048-update preference release was the only one to pass the combined exact-answer, speed, and prose criteria. The two supervised parents reached 84 and 89 of 224 at eight bits. Both missed all financial reports. The 4,096-update distilled parent delivered 77/224 in 146.6 seconds at eight bits. Removing its additional attention visit at identical weights cost eight registered correct deliveries in the first fit and gained two in the independent fit. The mean effect of adding the visit was 1.34 points (95% interval −0.45 to 3.13). After preference training, removing that visit raised exact deliveries from 97 to 99 and reduced service time from 132.0 to 122.3 seconds. The first 512 preference updates increased delivery to 89/224 in 142.6 seconds. [Training history, paired interventions and releases](docs/GENERALIST.md)

Two further 2,048-update fits used the same verified reader disagreements and natural examples. Answer loss yielded 89/224 exact answers and an additional competing-answer penalty yielded 86/224. Both missed the preference parent’s 97 and failed the broader deployment gate. [Matched exposures, cost and outcomes](docs/GENERALIST.md#matched-fit-on-verified-answers)

On 192 fresh rulebooks, transferring the earlier specialist's learned update into the preference reader increased complete edited-and-stable groups from 0 to **61/192**, including **60/64** one-operation worlds. All 61 successes used transition tables and questions seen in specialist training up to renaming. The model solved 0/64 at the unseen third depth. On the same weights ordinary exact deliveries fell from 97 to 30 of 224. Keeping the entire specialist update at rank 48 recovered eight ordinary answers and solved 62/192 rulebooks. Both the installed revised-answer example and a two-operation failure are reproducible. [Task transfer, costs and normal CLI](docs/GENERALIST.md#what-transferred-with-the-specialist-weights)

Two 512-update fits now isolate the loss on intermediate reasoning at matched exposure and nearly identical training time. For the separate calculator comparison, source review found published programs answering the wrong year or using a stale maximum after an edit. The corrected enrollment preserves all 64 evaluation companies and both numerical answers in each edition. [Fit identities and operand audit](docs/GENERALIST.md#learning-the-intermediate-reasoning-tokens)

**Confirmed one-operation rule acquisition.** On 120 new one-operation rulebooks, the ordinary student solved 110 and 112 complete changed-and-stable groups in two fits, versus 19 for their starting checkpoint and zero for untouched Base. The recurrent writer solved 113 and 116. Across 360 worlds spanning one to three operations, its mean advantage over matched ordinary training was 1.81 points (paired 95% interval 0.00 to 3.75), below the five-point target. On a separately enrolled set of 40 two- and three-operation worlds, carrying each ordinary model’s own generated station between reads raised complete groups from 0 to 32 and from 3 to 33 across two fits. The host splits the public question into named operations. The typed executor solved 360/360. [Paper](paper/procedure/procedure.pdf) · [Software, measurements and recovery](docs/PROCEDURE.md)

**Memory pilot paused at the owner’s request.** The last verified optimizer checkpoints are mixed carry at 1,850/5,000 updates and the full-cache twin at 1,750/5,000. Both adapter releases are from the same 1,750-update horizon. The six-fact confirmation and ordinary-retention panels remain sealed. The only matched development check at step 1,000 gave both arms 4/4 full-cache and 0/4 state-only. The acquisition question remains open. [Checkpoint identities, cost and resume command](docs/PAIRED_SUCCESSOR.md#owner-requested-pause)

**Full-document routing pilot.** On 60 locked three-move queries, untouched Base scored 22, the trained K1 twin 43, and trained K2 41. K2 took 28.54 seconds against 23.84 for K1 and missed its trained-control and equal-time gates. Using the K2-trained weights for one ordinary visit also yielded 43. [Paired checkpoints and results](docs/PAIRED_SUCCESSOR.md#trained-routing-outcomes)

Can repeating four pretrained layers help a small language model use the evidence it has read? LoopQwen tests that question on an **18 GiB Apple M3 Pro**, using native MLX, a Qwen3.5-0.8B text decoder, real tool callbacks and complete documents.

## V3 research status

**Native-state result.** On the fresh six-fact writer–reader panel the 5,000-update n1 adapter recovered 41/48 codes with tuned weights on both sides of the GDN-only handoff. Untouched Base and both crossed interfaces scored 0/48. On the older fixed development panel the tuned checkpoint scored 73/80. The historical complete donor-GDN follow score uses the same deterministic inputs in reversed pair order. The routing probes measure linear readout at specific positions. [Writer–reader study](docs/NATIVE_HANDOFF.md) · [Historical results](docs/LOOPQWEN_N1_NATIVE_STATE.md)

**Serving and training.** Across 32 explicit-code queries, tuned GDN recovered 18, exact token replay recovered 29, and a keyed text store recovered all 32. A fixed-order native training path reproduced a resumed update. Its measured 5,000-update mixed/twin forecast was 11.11 hours before evaluation, above the six-hour ceiling. Full-history Base solved 0/32 strict work-order pairs and 4/32 after allowing a final period on development. That earlier study left ordinary retention, natural-text transfer and depth on a carried policy untested. [Serving measurements and stop decisions](docs/NATIVE_HANDOFF.md#what-the-saved-history-buys)

**Earlier (m1, hidden-history memory):** a compact learned state preserves a pending persistent-discount policy that the visible state hides (boundary reset and snapshot-only: 0% complete pairs; state beats reset by +24.7 points, lower bound +17.5) but exact arithmetic compounds with depth, so pair success is 24.7% (bar 60%) and six-operation complete state 20.7% (bar 50%). Memory claim not earned; language integration not run. [Memory page](docs/LOOPQWEN_V3_MEMORY.md)


**The integrated v3 fit failed, but a follow-up diagnostic (lineage d1) located where performance is lost.** The original
module and pivot P1 were indistinguishable from untouched Base on development (best 33/187 vs
31/187) with typed fields at chance. Diagnostics with a fresh audited set: the routing start node is
blindly readable from both Qwen banks (95.7% final, 98.8% mid) and ledger facts from the mid
bank (98.6% full vector, +32.1 over final blind); so the earlier "bank cannot support extraction" reading
is withdrawn. In a clean typed arm a repaired shared transition (LayerNorm plus state noise)
executes unseen six-step routing programs at **98.7%** (300 fresh groups; 98-100% at 7-8 steps; retained-state
advantage +75.0 points) and survives a counterfactual handoff (restore 100%, swap moves 100% to the
donor, reset 43%). **Ledger fails** at exact total arithmetic after a single operation (41%). No integrated
text candidate was earned or built; no Base comparison, adaptive curriculum or sealed test was run and none
deserves GPU time yet. [Diagnostic](docs/LOOPQWEN_V3_DIAGNOSTIC.md) · [Results](docs/LOOPQWEN_V3_RESULTS.md)
· [Run guide](docs/LOOPQWEN_V3.md) · [Registration](research/diagnostics/loopqwen-v3/registration.md)

## V2.1 research status

**The v2.1 mechanism gate and its repair both missed.** On fresh three-transition cases
the repaired checkpoint scored **153/240 at K3 versus 70/240 at K1** (+34.58 points).
At fixed K3 the child gained 4.17 points over its parent on those cases, concentrated
in routing. Both checkpoints solved **0/20 complete one-fact ledger pairs**. The
child scored 105/240 at K6 versus 106/240 at K3 on fresh six-transition problems.
The activation swaps failed their controls, leaving the causal mechanism unresolved.
The original depth panel shares instances with development, and the separately
corrected original natural-answer score has a paired interval that spans zero.
Storage recovery, native decoder execution and the portable verifier passed independently.
[Results and verdicts](docs/LOOPQWEN_V21_RESULTS.md) · [Run guide](docs/LOOPQWEN_V21.md)
· [Store](docs/STORE.md) · [Draft paper](paper/loopqwen-v21/loopqwen-v21.pdf)

## V2 research status

**The v2 study closed after two development misses.** The trained two-pass candidate gained 6.25 percentage points over untouched Base on the first screen. The one permitted correction lost 9.72 points on fresh development sources. Neither checkpoint earned sealed confirmation. Broad parity and a verified 15% relative improvement remain open. [Development results and paired intervals](docs/LOOPQWEN_V2_RESULTS.md) · [V2 draft paper](paper/loopqwen-v2/loopqwen-v2.pdf)

| Development screen | Independent sources | Untouched Base | Trained candidate, two passes | Paired difference, 95% interval |
|---|---:|---:|---:|---:|
| First fit, update 986 | 24 | 20.83% | 27.08% | +6.25 points [−16.67, +27.08] |
| Correction, update 676 | 28 | 34.72% | 25.00% | −9.72 points [−23.61, +2.78] |

Holding weights fixed, a second pass lost one supported edited-document answer and fixed zero strict tool or edited-document cases on each screen. On the correction it increased warm runtime across the screen from 27.55 to 32.30 seconds. The remaining research question is how to turn the available evidence into the right operation and carry its verified result through to the user. [Research handoff and open questions](RESEARCH_GOAL.md#v2-research-handoff)

## Run the v2 research checkpoint

On Apple Silicon, the run guide covers environment setup and restoration of the pinned Base and fitted candidate. With the correction export already restored, this command runs one real tool exchange locally.

```sh
.venv/bin/python -m loopqwen ask --checkpoint exports/loopqwen-v2/correction-k2 --tool-format qwen --calculator --prompt 'Use the calculator. What is 35 minus 18?' --max-tokens 512 --trace
```

[Restore the correction](docs/LOOPQWEN_V2.md#restore-correction-update-676-without-fitting) · [Replay the measured comparisons](docs/LOOPQWEN_V2.md) · [Disk footprint and storage recovery](docs/STORAGE.md)

## What the v1 experiment found

[Published v1 paper](paper/grounded-answers/grounded-answers.pdf) · [Version 1.0 release](https://github.com/lukifer23/LoopQwen-MLX/releases/tag/paper-v1.0)

The v1 checkpoint executes layers 12–15 twice, for 28 layer visits per token. Untouched Qwen Base uses 24. The loop retrieved a changed age that one pass misreported, but still omitted the requested subtraction. Its four-family development gain was **+2.08 percentage points** (paired 95% interval **−9.72 to +15.97**). The interval crosses the two-point deployment margin.

| Evaluation | Untouched Base | Trained loop, two passes |
|---|---:|---:|
| Supported short answers, 512 generated tokens per turn | 2/27 | 5/27 |
| Supported book answers, two novels × two editions | 1/4 | 0/4 |
| Five standard multiple-choice benchmarks, 50 items each | 148/250 | 150/250 |
| Completed local jobs requiring executable tools and follow-ups | 0/2 | 0/2 |

The output allowance mattered. At **128 generated tokens per turn**, the loop met the minimum development gate at **+13.89 points** (paired 95% interval **+2.78 to +22.22**). At 512, Base gained two chat answers and one book answer. Both models scored zero on the verified tool openings at both allowances. [128-token decision](docs/measurements/middle-depth/direct/parent-128.json) · [512-token decision](docs/measurements/middle-depth/direct/parent-512.json)

The custom score gives reasoning, tools, chat and documents equal weight. The standard benchmarks use candidate likelihoods and have a separate paired interval of −2.8 to +4.4 points. Holding the trained weights fixed, one, two and three passes solved **10, 5 and 3** of the 27 short requests. The measured advantage over Base depends on the task and does not establish a general benefit from extra depth. [Per-source outcomes](paper/grounded-answers/grounded-answers-sources.csv) · [Benchmark breakdown](docs/measurements/middle-depth/standard-five/result.json) · [Depth intervention](docs/measurements/middle-depth/direct/short-depth-probe.json)

## Reproduce the published v1 study

From the checkout on Apple Silicon, install the locked Python 3.12 environment. The standalone guide restores both independent BF16 model directories from one pinned upstream snapshot and the published research weights.

```sh
uv sync --locked
.venv/bin/python -m loopqwen resources
```

- [Restore the models and run a real calculator prompt](docs/STANDALONE_MIDDLE.md). Each CLI invocation loads one model and exits.
- [Rebuild the paper and verify its figures and evidence](paper/README.md). This uses archived measurements and requires no new training.
- [Inspect the training method](docs/TRAINING.md), [release criteria](docs/RELEASE_EVIDENCE.md) and [worker accounting](docs/measurements/middle-depth/accounting/direct-development-close.json).
- [Run the earlier offline assistant](RESEARCH_HISTORY.md#run-the-offline-assistant) or [browse the historical experiments and their commands](RESEARCH_HISTORY.md). The [paper archive](paper/README.md#historical-publications-and-assets) contains the earlier manuscripts and figures.

[Documentation index](docs/README.md) · [Citation metadata](CITATION.cff)

Project code is distributed under the [MIT license](LICENSE). The model restoration kit uses the pinned upstream checkpoint and preserves its license.
