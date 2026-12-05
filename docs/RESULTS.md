# Local results on Apple M3 Pro

Training the 0.8B reader to emit an executable calculation solved **44/64 complete FinQA companies and 27/52 TAT-QA tables**. Its matched scalar twin solved 5 and 17, and untouched Base solved zero on both. The program reader lost 12 exact answers against its parent on 224 ordinary requests and took 81.55 seconds longer. The preference reader remains the general release. [Trained releases, paired results and installed failure](GENERALIST.md#learning-to-commit-a-calculation)

An installed consumer reused saved calculations on **94/116 amended arithmetic requests**. It finished 50/64 and 33/52 complete groups, compared with 48 and 32 using fresh grounded reads throughout. Two individual answers regressed. On the installed 12-source panels, amended-request wall time fell **77% on FinQA and 69% on TAT-QA** with identical complete-group counts. [Saved artifacts, failure cases and CLI commands](GENERALIST.md#reusing-a-grounded-calculation-after-a-source-amendment) The extended grounded-training fit delivered 90/224 ordinary exact at both allowances and missed the matched quality threshold. [Stage decision](GENERALIST.md#extending-source-grounded-intermediate-supervision)

On constructed revisions to service shortlists the preference model completed **20/24 four-answer groups in 11.69 seconds**, versus **5/24 in 49.57 seconds** for untouched Base. A keyed program solved all 24 in 0.29 ms. [Native outputs, rescues, spoils and executable checks](GENERALIST.md#selecting-the-revised-service-record)

A locally trained reader wrote calculations that executed to the correct value on 64 of 128 original and revised report questions. Checking its operands against the source and falling back to retrieval solved **33/64 complete companies**, versus **25/64** for retrieval alone. The combined replay took 41.55 seconds versus about 0.14 seconds for retrieval across 256 requests. On the ordinary seven-domain panel both preference seeds kept their original exact scores. [Native programs, paired errors and costs](GENERALIST.md#when-the-preference-reader-writes-a-usable-calculation)

On the seven-domain development panel, the 2,048-update trajectory and answer-only fits tied at 88/224 exact in 161.58 and 84.35 seconds. At 1,024 output tokens they delivered 91 and 89 exact, with 92 and 91 screened answers. Base delivered 56 exact and 104 screened at that allowance. The registered decision closed this training comparison. [Every matched operating point and stage decision](GENERALIST.md#price-of-extending-both-matched-objectives)

Extending full-trajectory training from 512 to 2,048 updates raised the short score from 85 to **88/224** with 22 rescues and 19 spoils. Story F1 rose from 55.60 to 73.09. Giving the earlier model a longer decode already reached 72.87. [Source-paired outcomes, timing crossover and retention](GENERALIST.md#price-of-extending-both-matched-objectives)

On 32 fixed direct-template writing requests, one blinded automated reviewer judged **5/32** products complete for untouched Base, **5/32** for the trained 0.8B preference reader and **18/32** for the four-bit 4B instruction reader. A separate review gave the public four-bit 0.8B instruction sibling 6/32. All four failed to write the requested hotel ad. [Per-request grades, limitations and paired outcomes](GENERALIST.md#what-the-direct-readers-actually-wrote)

A third shared reader trained on source-supported intermediate steps delivered **92/224 exact in 108.69 seconds**, versus **85/224** for each matched training control and **19/224** for untouched Base. Its seven-answer gain over each control missed the registered five-point threshold. [Trained release, paired intervals and counterexamples](GENERALIST.md#source-grounded-supervision-at-matched-exposure)

The four-bit 4B instruction model gained 78 exact answers by using direct prompts. At that operating point it delivered 25 more screened answers than the direct preference student and required 390.88 more seconds per 224 requests. [Common-prompt comparison and measured frontier](GENERALIST.md#practical-readers-with-a-direct-answer-budget)

On an independently authored print order, the full-trajectory reader wrote three correct subtractions and delivered the wrong scalar each time. Execution corrected those three answers. Both trained readers still gave 925 for a revised 635 cap. [Installed intervention and costs](GENERALIST.md#installed-document-revision-and-arithmetic-delivery)

The second 2,048-update preference fit delivered **98/224 exact in 127.58 seconds** against **19/224 in 280.16 seconds** for untouched Base at the original thinking allowance. The first seed delivered 97 in 131.99 seconds. At 1,024 tokens the two-seed average gained 18.97 exact points (95% interval 12.50 to 25.23) and 3.35 screened-content points (−2.46 to 9.15). Both fits passed prose retention and missed the all-domain content gate. Removing the extra attention visit gave 99 and 98 exact answers, respectively, in 122.35 and 120.74 seconds. The rank-16 average of the preference fits scored 95/224. [Independent evidence and release costs](GENERALIST.md#independent-preference-fit) · [Within-checkpoint visit effects](GENERALIST.md#what-the-extra-visit-changed-in-the-second-preference-fit)

A fully fitted 2,048-update verified-answer reader delivered 86/224 against the preceding preference release's 97. On fresh rulebooks a separate transfer of the confirmed specialist weights increased complete groups from zero to 61/192 but cost 67 ordinary correct answers. The joint criterion failed. [Verified-answer fit](GENERALIST.md#the-complete-verified-answer-reader) · [Procedure transfer and installed examples](GENERALIST.md#what-transferred-with-the-specialist-weights)

The long-allowance preference model endorsed 46 correct choices on 64 science and commonsense requests versus 40 for Base. The registered exact-format totals were 45 and 21. One automated reader reviewed 58 distinct nonliteral replies across ten configurations. The source-paired interval for the six-answer semantic gain spanned −4.69 to 23.44 points. [Development sensitivity analysis](GENERALIST.md#delivered-choices-at-the-longer-allowance)

The 2,048-update preference release delivered **97/224** exact development answers in **132.0 seconds**, versus **19/224 in 280.2 seconds** for untouched Base. Six domains improved and financial reports tied. The paired gain was 34.82 percentage points (95% interval 29.02 to 40.63). Both prose-loss margins passed. The separate content screen favored the student 111 to 53 overall, with a one-answer loss on financial reports that exceeds the registered per-domain tolerance. On an original room-scheduling problem the installed student gave 30 minutes per speaker and Base correctly gave 15. Both seeds completed 3,072 supervised examples on the same 131,371 target tokens, taking 1,098.48 and 1,078.05 training seconds. The 2,048-update preference release was the only one of ten configurations to pass the combined exact-answer, speed and prose criteria. Its first seed still misses the separate content criterion. At the supervised stage the two eight-bit fits delivered 84 and 89 of 224, versus 19 for Base. Both scored 0/32 in finance. The independently fitted preference release has since completed the same panel. Transfer remains gated. [Paired measurements and installed responses](GENERALIST.md#continuing-preference-training-to-2048-updates)

Averaging both supervised readers’ learned updates yielded 97/224 in 95.46 seconds. Against the stronger parent this recovered 12 and spoiled four (3.57 points, 95% interval 0.45 to 7.14). The merged reader missed finance and the five-point within-stage gain criterion. [Release, evidence and costs](GENERALIST.md#one-deployed-reader-from-two-independently-trained-updates)

The additional attention visit at distilled weights gained eight registered exact answers at the first seed and lost two at the second. Its fixed-seed mean advantage was 1.34 points (95% interval −0.45 to 3.13). [Independent schedule intervention](GENERALIST.md#the-independent-distilled-model-reverses-the-visit-effect)

At the selected preference weights the additional attention visit rescued two correct answers and spoiled four. A single visit delivered 99/224 in 122.35 seconds versus 97 in 131.99 seconds with both visits. Before preference training the additional visit had rescued nine and spoiled one. Across the same sources the visit’s effect on exact delivery changed by −4.46 points (95% interval −8.04 to −1.34). [Four-way paired comparison](GENERALIST.md#how-preference-training-changed-the-value-of-the-extra-visit)

Under the same 64-token answer reservation, the student delivered 94 exact answers and Base 22. Their visible-content counts were 108 and 91. A review of all 32 newly positive Base science and commonsense screen flags found 17 supported choices, 13 unresolved replies and two contrary choices. [Checked decisions and costs](GENERALIST.md#reserving-the-last-64-tokens)

The independent second distillation fit consumed the same 225,449 hard targets and 183,994 shared teacher distributions in 1,085.90 optimizer seconds. Its last two optimizer generations have been restored. [Matched exposures and releases](measurements/generalist/replication/distilled-4096.json)

The new generalist campaign trains directly from pinned Base on eight source families. At 768 training examples it completed 86/224 development requests exactly, versus 19 for Base, in 95.5 versus 280.2 seconds. At 3,072 examples the same fit scored 81/224 in 107.4 seconds. The first distilled release scored 70/224 at int4. Deploying the same weights at int8 brought both ordinary-prose losses within the retention margin. Broad superiority remains unverified. [Live results and reproduction](GENERALIST.md)

The 4,096-update distilled release at eight bits solved 77/224 in 146.6 seconds against 19/224 in 280.2 for untouched Base. Five domains improved, school math tied, and finance trailed by one answer. It passed the prose margins and missed the broad quality threshold. [Paired scores and timings](measurements/generalist/comparison/development/thinking/distilled-12031-4096-q8.json) · [Installed demonstration](measurements/generalist/installed/distilled-12031-4096-q8.json) The second visit at these exact int8 weights rescued nine answers and spoiled one, increasing correct deliveries from 69 to 77 for 1.11 additional batch seconds. [Single-visit intervention](measurements/generalist/comparison/development/thinking/distilled-12031-4096-q8-vs-distilled-12031-4096-q8-once.json)

With 1,024 tokens per request, Base reached 56/224 and the student stayed at 77/224. The content screen favored Base 104 to 90. Base solved ten school-math problems to the student's five. The student took 235.76 seconds versus 447.34 for Base. [Common long-budget comparison](measurements/generalist/comparison/development/thinking-long/distilled-12031-4096-q8.json)

A further 512 native preference updates yielded 89/224 in 142.56 seconds, up from the parent's 77/224 in 146.60 seconds. The content screen improved in every family against that parent. The difference in exact deliveries was 28 rescued and 16 spoiled (5.36 points, 95% interval −0.45 to 11.16). The new release passed both prose margins and missed the original instruction-following margin by one answer. At 1,024 tokens it delivered 89/224 in 202.33 seconds against 56/224 in 447.34 for Base. Their content-screen counts were 106 and 104 (paired difference 0.89 points, −5.36 to 7.14). [Release, costs and all comparisons](GENERALIST.md#preference-training-and-longer-worked-answers)


**Confirmed one-operation rule acquisition.** On 120 new one-operation rulebooks, the ordinary student solved 110 and 112 complete changed-and-stable groups in two fits, versus 19 for their starting checkpoint and zero for untouched Base. The recurrent writer solved 113 and 116. Across 360 worlds spanning one to three operations, its mean advantage over matched ordinary training was 1.81 points (paired 95% interval 0.00 to 3.75), below the five-point target. On a separately enrolled set of 40 two- and three-operation worlds, carrying each ordinary model’s own generated station between reads raised complete groups from 0 to 32 and from 3 to 33 across two fits. The host splits the public question into named operations. The typed executor solved 360/360. [Paper](../paper/procedure/procedure.pdf) · [Software, measurements and recovery](PROCEDURE.md)

**Memory pilot paused at the owner’s request.** The last verified optimizer checkpoints are mixed carry at 1,850/5,000 updates and the full-cache twin at 1,750/5,000. Both adapter releases are from the same 1,750-update horizon. The six-fact confirmation and ordinary-retention panels remain sealed. The only matched development check at step 1,000 gave both arms 4/4 full-cache and 0/4 state-only. The acquisition question remains open. [Checkpoint identities, cost and resume command](PAIRED_SUCCESSOR.md#owner-requested-pause)

**Full-document routing pilot.** On 60 locked three-move queries, untouched Base scored 22, the trained K1 twin 43, and trained K2 41. K2 took 28.54 seconds against 23.84 for K1 and missed its trained-control and equal-time gates. Using the K2-trained weights for one ordinary visit also yielded 43. [Paired checkpoints and results](PAIRED_SUCCESSOR.md#trained-routing-outcomes)

## A12 · paired fitting and full-history routing

The successor passed its saved-tensor and immediate-output restoration checks. Three native continuations gave identical greedy answers across 32 development cases with finite variation in gold likelihood. The full-history routing development grid selected three moves under its independent rule. Base solved 5/12 original worlds answer-only and 9/12 with a written trace at that depth. K1 matched stock at initialization and the 28-slot K2 decoder retained independent state for its additional four visits. [Production registration](../research/diagnostics/paired-successor/registration.md) · [Routing qualification](measurements/routing-successor/qualification.json)


The two routing fits completed 300 matched updates each with 1,556,480 shared trainables. Their adapter file SHA-256 prefixes are `0893216582b6` (K1) and `3dd868c1b70a` (K2). Both retained optimizer generations per lineage passed content verification. [Adapter identities](../adapters/routing-successor/release.json)

## December 2 · native writer and reader

The original n1 adapter recovered 41/48 four-digit codes at six facts only when it both wrote and read the GDN state. Both crossed interfaces and untouched Base recovered zero. A fresh same-checkpoint replication gave 22/24. Crossing KV and GDN sources redirected the tuned reader toward the recurrent donor, frequently yielding neither code. [Evidence, costs and restore](NATIVE_HANDOFF.md)

**Serving and replication.** Across 32 explicit-code queries, tuned GDN recovered 18, exact token replay recovered 29, and a keyed text store recovered all 32. A fixed-order native training path reproduced a resumed update. Its measured 5,000-update mixed/twin forecast was 11.11 hours before evaluation, above the six-hour ceiling. Full-history Base solved 0/32 strict work-order pairs and 4/32 after allowing a final period on development. That earlier study left ordinary retention, natural-text transfer and depth on a carried policy untested. [Serving measurements and stop decisions](NATIVE_HANDOFF.md#what-the-saved-history-buys)

## LoopQwen v2.1

The selected 500k checkpoint improved held-out three-transition endpoint accuracy from
34.58% at K1 to 60.42% at K3 (**+25.83 points**, paired 95% +17.50 to +34.58) but missed
the registered 70% absolute bar. The one permitted repair added text-level
intermediate-state supervision: on fresh items it raised the same weights by **+4.17
points** (95% +0.00 to +8.33), almost all of it routing (+13.75), but it did not repair the ledger (+2.5 points against a +10-point development
bar) and unseen six-transition cases stayed at 43.75% with K6 flat against K3. Two misses
close the memory, curriculum and product branches. Two published readings are corrected:
free generation rose (+3.42, 95% −1.32 to +8.16) rather than falling, and the development
panel turned out to be an instance subset of the held-out gate panel. [Results and verdicts](LOOPQWEN_V21_RESULTS.md) · [Run guide](LOOPQWEN_V21.md) · [Store](STORE.md)

## LoopQwen v2

The targeted correction scored 25.00% against 34.72% for untouched Base across six equally weighted families on development sources. Confirmation and public parity closed before scoring. The results guide gives both checkpoints’ paired intervals, real tool trajectories and same-weight second-pass outcomes. [V2 results](LOOPQWEN_V2_RESULTS.md) · [Open questions](../RESEARCH_GOAL.md#v2-research-handoff)

## Grounded answers at update 576

At 512 generated tokens per turn, the two-pass loop solved 5/27 short requests and 0/4 complete-book questions. Untouched Base solved 2/27 and 1/4. The four-family difference was +2.08 percentage points (paired 95% interval −9.72 to +15.97). At 128 generated tokens, the loop cleared the minimum development gate (+13.89 points). All five successes at that allowance came from chat or reasoning. The registered selection closed at 512 tokens with a development miss. [Final paper](../paper/grounded-answers/grounded-answers.pdf) · [Source-level outcomes](../paper/grounded-answers/grounded-answers-sources.csv) · [Selection decision](measurements/middle-depth/direct/development-close.json)

<a name="current-finding-and-research-history"></a>

## Earlier research on categorical maps

Phase 6 trained a matched seed-109 recurrent model with randomized display order. It completed 2,873/3,072 paths across eight shuffles of 384 development maps. Canonical third-hop accuracy reached 360/384 and missed the 95% floor by five maps. [Phase 6 results](PHASE6_RESULTS.md)

Phase 5 trained on 3,840 eight-node maps. The installed recurrent checkpoint completed all three hops on 384/384 unseen canonical development maps, compared with 1/384 complete paths for dense middle and 10/384 for dense full. Shuffling the displayed edges cut third-hop accuracy to 36/64 and missed the registered promotion threshold. Confirmation remains sealed. That finding motivated the Phase 6 matched comparison. [Phase 5 report](PHASE5_RESULTS.md) · [Decision record](measurements/phase5/decision.json) · [Verification record](measurements/phase5-review.json)

The earlier language-model studies measured generated answers on different tasks. Their reports cover richer supervision, gated recurrence and joint-exit training. The pilot and extended measurements follow below. [Phase 2](PHASE2_RESULTS.md) · [Phase 3](PHASE3_RESULTS.md) · [Phase 4](PHASE4_RESULTS.md)

## 200-update paired pilot

Training adapted the loop. Enabling the six-layer recurrence without training cut procedural exact accuracy from 28/110 to 14/110. Training the shared adapters brought it to 50/110. The equally trained dense twin reached 61/110. Among their paired answers, both models got 47 right, the dense twin alone got 14 right, and the loop alone got three right. The trained loop's answer NLL was 0.6392 versus 0.5613 for the dense twin. Its prose NLL was also higher. This run favors the dense control.

Each twin processed 1,600 examples, 41,833 nonpadding input tokens and 8,540 supervised next-token labels. The sequence cap was 64, with eight accumulated single-document microbatches. Average completed update time was 0.654 s dense and 0.870 s looped. Total training-loop wall time, including validation and checkpointing, was 135.0 s and 179.2 s respectively. The effective layer-execution multiplier was 1.25 and the measured update-time multiplier was 1.33. Both peaked near 1.83 GiB allocated by MLX.

Applying the trained loop checkpoint at K=1,2,3 yielded 51, 50 and 43 correct answers. K=2 had the lowest answer NLL of those three depths. An increased dense output-token allowance left its procedural accuracy and actual work unchanged because it already stopped at EOS. All primary arms scored 0/16 on short-answer GSM8K and 0/8 on the selected numeric MATH slice. These numbers describe this prompt and decoding protocol. [Full pilot comparison](PILOT.md) · [Machine-readable results](measurements/pilot_comparison.json)

## 1,000-update paired experiment

Each extended twin processed the same 4,000 examples, 103,637 input tokens and 21,289 supervised labels. Dense used 0.233 s per optimizer update, 444.5 input tokens/s and 2.70 GiB peak allocation. The recurrent model used 0.329 s, 315.4 input tokens/s and 2.69 GiB. Total training-loop wall times were 239.1 and 336.3 seconds. The final training batch losses were 0.7357 and 0.8299. The final fixed validation slice gave answer NLLs of 0.2216 and 0.2679.

On the 110 held-out procedural questions, the extended dense twin scored 65/110 (59.1%) and the loop scored 59/110 (53.6%). Answer NLLs were 0.4983 and 0.5348. Both got 55 questions right, dense alone got ten, and loop alone got four. On the same trained loop checkpoint, increasing K from 1 to 2 raised accuracy from 55/110 to 59/110 and lowered answer NLL from 0.6157 to 0.5348. K=3 fell to 41/110. Thus the second pass contributed useful task performance within the recurrent checkpoint, while the matched dense model still performed better with less compute. Both extended twins scored 0/16 on GSM8K. The loop scored 1/8 on the numeric MATH slice and dense scored 0/8. [Extended comparison](EXTENDED.md) · [Per-example extended outputs](measurements/extended_outputs.json.gz)

The November 23, 2026 pilot checkpoints record training commit `dc18b825073cbb00374305b044bd5aa247dad741`. Both extended runs record `eb7569d61f64523c15802fe27ce6ffc3fa91b86f`. Each pair used seed 41. All checkpoint generations retain their fully resolved configuration and data-order digest.

## Hardware, precision and performance

The host is an Apple M3 Pro with 5 performance and 6 efficiency CPU cores, 14 GPU cores and 18 GiB unified memory. At setup, 5.23 GiB was reported available. The environment used macOS 27.3, arm64 Python 3.12.12, MLX 0.32.4 and MLX-LM 0.32.2. The text state contains 752,390,432 BF16 and 2,592 FP32 parameters. The K=2 wrapper references exactly the same 320 tensors as the baseline. Both have 752,393,024 unique parameters before adapting. The 46 LoRA modules in the six-layer block add 1,336,320 FP32 parameters, for a total of 753,729,344. The merged model returns to 752,393,024 parameters.

At 64 prompt tokens the unadapted K=1,2,3 models decoded at 69.1, 57.2 and 47.0 tokens/s. The full K=2 checkpointed value-and-gradient pass on one 64-input-token document took 146.3 ms with the native GDN path and 545.5 ms with the upstream reference. Peak allocation fell from 2.95 to 1.82 GiB. Disabling activation checkpointing brought native time down to 129.1 ms at 2.10 GiB. Projecting the four scored rows of this 64-position document plus fused cross-entropy took 8.57 ms for loss and hidden gradient versus 19.69 ms with full projection and standard cross-entropy. Relative hidden-gradient error was zero on the measured document. [Benchmark table](BENCHMARKS.md) · [Raw benchmark and calibration data](measurements/benchmark.json)

The initial isolated 64-token GDN value-and-gradient measurement was 2.81 ms native versus 24.10 ms reference. The final benchmark measured 3.05 ms versus 22.99 ms. The largest relative gradient error across the isolated 32- and 64-token model-shaped initial cases was 0.00292. The largest pretrained GDN projection-parameter gradient error was 0.00280. These are relative L2 errors. Native backward reduction order introduces small run-to-run variation. [Initial primitive measurements](measurements/gdn.json) · [Projection gradients](measurements/gdn_projection.json) · [Repeatability diagnostic](measurements/backward_repeat.json)

## Verification and interpretation

The full real-weight integration suite passed all 14 tests. A second execution of the four backend-specific shared-gradient and checkpoint replay cases also passed. The four published adapter files and metadata were compared byte-for-byte with their final local training checkpoints.

K=1 logits matched the stock language model exactly. Cached and uncached decoding agreed on every greedy token of the short and 49-token test sequences at all three depths. The checkpoint round-trip test recovered every saved trainable tensor and optimizer tensor exactly. The BF16 merge changed verification-prompt logits by 1.62% relative RMS. Reloading the merged model with its bundled runtime reproduced the entire merged logit tensor byte-for-byte in a fresh process. [Architecture probe](measurements/probe.json) · [Cache checks](measurements/cache.json) · [Merged export verification](measurements/pilot_export.json)

The validation placement sweep used 16 calibration problems and frozen pretrained weights. Answer NLLs for six-layer spans starting at 6, 8, 10, 12 and 16 were 1.129, 0.969, 1.574, 1.504 and 0.982. These measurements describe untrained perturbations. All matched runs retained the preselected 10–15 span.

The evaluation uses one seed and a small set of familiar task families. Arithmetic answer training and EOS supervision are only a small part of the 100M-token full-weight reasoning-trace experiment in the literature. Pretraining exposure to public benchmarks is unknown. The six prose documents give a limited retention check. The strict first-line numeric scorer can reject a correct answer embedded in an explanation. Full fine-tuning, quantized export, adaptive-depth training and large reasoning-trace training were outside the measured runs.


The 1,000-update BF16 export had 1.56% merge-relative RMS on the verification prompt and reproduced its merged logits exactly in a fresh process. The published adapter bundle and the standalone merged export both greedily generated `391` followed by EOS for `Question: 17 × 23` followed by a newline and `Answer:`. [Extended export verification](measurements/extended_export.json) · [Recorded generation](measurements/extended_generation.json)

## Recommendation recorded after the 1,000-update experiment

Hold the six-layer span, adapters, data and token budget fixed, and compare direct K=2 training against the gradual K=1-to-K=2 curriculum in configs/gradual_loop.yaml. Run the matched dense control and both recurrent variants across three seeds. The initial doubling of the block disrupted the base model, but the longer-trained recurrent checkpoint gained four correct answers from its second pass. This comparison tests whether introducing that extra depth gradually closes the remaining dense-control gap. Use validation for choosing the schedule and a fresh untouched procedural split for the confirmatory result.

At the common 1,024-token allowance the 2,048-update student delivered 97/224 exact answers in 183.83 seconds against Base’s 56/224 in 447.34 seconds. The content screen favored it by seven answers, with an interval crossing zero. Keeping native decode slots filled reduced original-budget service time to 82.61 seconds for the student and 183.05 seconds for Base. Both scheduling gains narrowly missed the three-point quality noninferiority margin. [Source-level results and reproducible costs](GENERALIST.md#longer-reasoning-at-2048-preference-updates)

At 1,024 generation tokens, the 512-update full-reasoning and answer-only fits delivered 89 and 85 of 224 exact in 228.81 and 104.79 seconds. Untouched Base delivered 56 in 447.34 seconds. Full supervision rescued 26 and spoiled 22 against answer-only, with a paired 95% interval of −4.02 to 7.59 points. Both training lineages qualified for their longer cost-budgeted fit. [Results and horizon decision](GENERALIST.md#matched-reasoning-and-answer-training-at-512-updates)

Choosing worked programs using the public question and table headings raised complete revised FinQA exhibits from 10/64 to 25/64 and replicated on 52 TAT-QA tables, rising from 6/52 to 14/52. The index held the same 128 examples. The preference model kept 97/224 ordinary exact answers with unconditional fallback. [Measured tradeoff and installed system](GENERALIST.md#choosing-a-worked-program-from-public-table-headings)
