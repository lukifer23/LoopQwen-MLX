# LoopQwen versus untouched Qwen Base

## V3 research handoff

**Latest (lineage n1, Qwen's own recurrent state):** Qwen3.5-0.8B-Base's fixed-size GDN state carries *no* recoverable fact across a boundary (exact 4-digit recall 0%, against 93-100% for the attention KV, 60 pairs per size); a 9.3M-parameter LoRA fine-tune makes it carry (GDN-state-only recall 100% / 91% / 51% / 7% at 3 / 6 / 12 / unseen 24 units after 5,000 updates; donor swaps follow; shuffle control 0%) at some cost to full-cache recall. Base resolves routing on demand through attention (the current station is never decodable at the boundary). [Native-state page](docs/LOOPQWEN_N1_NATIVE_STATE.md)


**Next (registered, not run):** a literature review of adapter-based looping ([review](docs/LOOPQWEN_RELATED_WORK_2026.md)) shows our n1 result lacks a same-recipe twin control and an equal-memory/cost test. Plan: n2 (twin, mixed objective, three seeds, equal-memory crossover), then r1 (damped depth loop on Qwen3.5-0.8B with unlooped twin). Summary-sourced numbers in the review still need verification against the PDFs.


**Latest (m1):** compact state carries a hidden pending-policy (boundary reset and snapshot-only 0% complete pairs, state beats reset +24.7, lower bound +17.5), but pair success 24.7% < 60% and six-operation complete state 20.7% < 50%: memory claim not earned, language integration not run. [Memory page](docs/LOOPQWEN_V3_MEMORY.md)


The integrated v3 modules failed (best 33/187 vs Base 31/187, typed fields at chance), and the
authorised d1 diagnostic located the loss. Reading is not the main loss: routing start node blindly
readable at 95.7%/98.8% (final/mid bank), ledger facts at 98.6% from the mid bank. The transition is:
a plain MLP transition fits 1-3 steps then drifts (routing six-step 36.7%); a contractive repair
reaches **98.7% at six steps on fresh groups** with a working counterfactual state handoff; ledger
fails at exact total arithmetic (41% after one operation). No integrated text candidate was earned,
so equal-time adaptive curriculum and the sealed Base comparison stay unfunded.
[Diagnostic](docs/LOOPQWEN_V3_DIAGNOSTIC.md) · [Results](docs/LOOPQWEN_V3_RESULTS.md) ·
[Registration](research/diagnostics/loopqwen-v3/registration.md)

## V2.1 research handoff

The v2.1 mechanism branch is **closed after two misses**. A 4-12-8 decoder (frozen
prelude 0-3, weight-tied body 4-15, frozen coda 16-23) was fitted from untouched Base
to 500,853 positions and pinned at step 491. On 240 original three-transition presentations the
same weights solved **145 at K3 versus 83 at K1**, a paired **+25.83 points** (95%
+17.50 to +34.58); routing gained +21.25 and power +55.00, while ledger stayed at
11.25%. K3 reached **60.42%**, below the registered 70% absolute bar. The donor-state
intervention was null, K6 reached 35.00% and was 7.50 points worse than K3.
[Results](docs/LOOPQWEN_V21_RESULTS.md) · [Registration](research/diagnostics/loopqwen-v21/registration.md)

**The permitted repair was used and missed.** It supervised the successive ledger states
through the ordinary vocabulary head at exits 1..T-1, trained on one to three transitions
and kept four- and six-transition cases out of fitting. The development screen gained
**+2.5 points** of complete ledger answers against a +10-point bar, so the run stopped at
120,000 positions. On fresh cohorts sharing no lineage with earlier panels the locked
child scored **153/240 at K3 against the parent's 143/240 (+4.17, 95% +0.00 to +8.33)**:
routing 57→68, ledger 6→5, and power unchanged. On the one-fact ledger panel the
individual counts went from 2/40 to 3/40 and both checkpoints scored 0/20 complete
pairs. Same-weight depth
still helps (+34.58 [+28.33, +40.83]) but K3 reaches 63.75%, unseen six-transition cases
stay at 43.75% and K6 is flat against K3 (−0.42 [−3.33, +2.08]). Natural delivery improved in free form only:
probe 51→51, free 29→38 correct and 36→61 complete. [Repair](docs/LOOPQWEN_V21_RESULTS.md#repair-locked-evaluation-on-fresh-items)

Three passes improved structured three-transition answers on the same weights. The
fresh child cohort supports the depth effect. The activation swaps failed their
controls on both checkpoints, leaving the causal attribution unresolved. The
norm measurements describe one sanity-check pair. K6 falls short of the extrapolation
gate on both checkpoints, each measured on its own cohort. Storage recovery, native
decoder execution and the portable Wasm verifier passed independently.
[Run guide](docs/LOOPQWEN_V21.md) · [Store](docs/STORE.md)

The corrected original natural-answer score is 81→94 (+3.42 [−1.32, +8.16]).
Development reused 120 one-transition and 120 three-transition instances from the
original evaluations. The original depth result therefore carries a selection
caveat. The locked repair used fresh evaluation lineages.

**Proposed v3 direction.** Keep the pinned Qwen backbone and train a separate recurrent
state module with read-only prompt features. Supervise its transitions using verifier
labels during training and require the model to write its own state at inference.
Test state dependence with matched-step resets and targeted swaps before scaling
natural-language training. [Next experiment](docs/NEXT_EXPERIMENTS.md#v21-close-and-the-next-question)

## V2 research handoff

The registered branch is **closed**. Native MLX qualification, two fits, two development screens, same-weight pass comparisons and offline CLI restores finished. The six-family development effect against untouched Qwen3.5-0.8B-Base was +6.25 points at update 986 (95% interval −16.67 to +27.08) and −9.72 at correction update 676 (−23.61 to +2.78). Each screen required at least +8 points and additional complete tool jobs and material-edit answers on at least two independent sources apiece. Both fits missed all three conditions and passed ordinary preservation. The 35 charged attempts used 1.12 of 24 native worker-hours. The two-miss rule ended the study. [Frozen registration](research/diagnostics/loopqwen-v2/registration.md) · [Final gate receipts](docs/measurements/loopqwen-v2/study-decision.json) · [Worker ledger](docs/measurements/loopqwen-v2/worker-manifest.json)

**What the errors locate.** The correction completed one of six tool jobs versus two for Base. On the freight job it added a discount, then failed to deliver the halved amount returned by the calculator. Even when both models received identical verified document facts, the correction delivered one of twelve supported answers and Base delivered seven. At identical fitted weights, a second pass lost one strict edited-document answer and fixed none on each screen. These observations motivate checking operand selection, operation and final delivery separately. [Paired trajectories, stage diagnoses and recurrence costs](docs/LOOPQWEN_V2_RESULTS.md)

**What remains unmeasured.** Neither fit advanced to the sealed six-family comparison or the separately enrolled second seed. The 2,000-item public parity panel, ARC-Challenge regression review, strict IFEval, DROP and the 1,024-token robustness panel have no v2 scores. Document openings reached 76 tokens in development. Transfer to complete 2K-token and longer documents remains open. The published v1 long-document results describe a different checkpoint. [Gate-by-gate disposition](docs/LOOPQWEN_V2_RESULTS.md#gate-disposition)

**A next experiment, if a new study is opened.** Use fresh source groups in which the same quantities take different roles, such as a charge or a discount. Score the model on the full job, including a follow-up that consumes its own tool result. For diagnosis, separately supply each model the same verified operands or the same real observation and grade its next action and final answer. Keep the whole-model comparison against untouched Base and register the budget, advancement threshold and stop rule before fitting. The v2 transports remain available for reproduction. [V2 run and restore guide](docs/LOOPQWEN_V2.md) · [Draft paper](paper/loopqwen-v2/loopqwen-v2.pdf)

## Published v1 study

The project evaluates one trained looped checkpoint against pinned, untouched Qwen3.5-0.8B-Base at ordinary depth. The study asked whether the loop could stay within two percentage points of Base overall and deliver materially better recall, executed tool work and time to a correct answer. The general improvement targets remain +5 and +10 points. Results on the two models quantify the effect of the complete training and architecture recipe. [Standing scope](research/diagnostics/middle-depth/direct-pair.md) · [Specialist thresholds](research/diagnostics/middle-depth/specialist-transfer.md) · [Final paper](paper/grounded-answers/grounded-answers.pdf)

## Development decision

Update 576 remains the reproducible BF16 research checkpoint. At the 512-token selection allowance, the two-point overall parity margin, minimum product gain and long-document accuracy threshold remain unestablished. At 128 generated tokens, the loop passed the minimum development gate (+13.89 points, paired 95% interval +2.78 to +22.22). Both models missed every tool and book opening at that allowance. The shorter-cap result and the failed selection decision are both part of the record. [Short-allowance decision](docs/measurements/middle-depth/direct/parent-128.json) The registered stop rules close promotion, sealed confirmation, second-seed fitting and additional architectures for this study. The complete source-copy release remains available separately. [Terminal decision](docs/measurements/middle-depth/direct/development-close.json) · [Model restoration and offline CLI](docs/STANDALONE_MIDDLE.md)

On the complete technical manuals, all six GNU Make requests finished. Base exhausted the output budget in every edition. The loop executed `1+1` and answered 2 in every edition, including when the correct answer changed from nine to five. On published GNU Tar, Base compared the wrong files. The 2,100-worker-second manual allowance ended during the loop’s 160,728-token Tar request. Seven of twelve requests have measured outcomes. Five have no grade. Make ties at zero for both recall and complete answers, and Tar transfer is unresolved. The seven source-linked archives occupy 61,018 bytes versus 2,969,216 bytes for the original compressed trajectories, with byte-identical restoration verified for each. [Graded requests and costs](docs/measurements/middle-depth/manual-recall/result.json)

At the experimental evidence cut, all 248 repository tests passed in 82 isolated native pytest processes. The subsequent publication review passed 249 tests across 83 modules, including a regression for reusing archived benchmark results. [Publication review](docs/measurements/middle-depth/publication-review/review.json) Across the original development ledger, 370 worker invocations consumed 6.21 hours, including resource stops and verification. The separate receipt-repair run at the earlier handoff charged 134.83 seconds before closing with zero updates. [Regression report](docs/measurements/middle-depth/full-regression-isolated.json) · [Complete development accounting](docs/measurements/middle-depth/accounting/direct-development-close.json) · [Earlier pilot closure](docs/measurements/receipt-repair-fit-streamed/closure.json)

## Results behind the decision

The update-576 direct comparison is complete on 27 short and four complete-book openings at each output allowance. At 512 generated tokens the four-family gain is +2.08 points (paired 95% interval −9.72 to +15.97). The loop returned the required facts on both Anne editions but supplied neither difference. Neither model recalled all the required facts on McTeague. The previous local tool jobs yielded zero complete jobs for either model. [Paired evidence](docs/measurements/middle-depth/direct/parent-512.json) · [Book recall and whole-answer grades](docs/measurements/middle-depth/parent-evidence-recall.json) · [Local operator jobs](docs/measurements/middle-depth/local-workflow-screen.json)

The specialist screen is complete. LoopQwen solved both versions of one of four changed arithmetic pairs and Base solved zero pairs. Both models scored 0/2 on public meeting transcripts and neither completed the local file handoff. [Source-level specialist results](docs/measurements/middle-depth/specialist-result.json)

The standalone update-576 pair completed all 500 standard benchmark evaluations in separate processes. LoopQwen scored 150/250 versus Base 148/250 across ARC-Challenge, HellaSwag, WinoGrande, OpenBookQA and SciQ. The paired interval extends below the −2-point parity margin. [Scores, uncertainty and efficiency](docs/measurements/middle-depth/standard-five/result.json) · [Individual loop outcomes](docs/measurements/middle-depth/standard-five/loop-grades.json) · [Individual Base outcomes](docs/measurements/middle-depth/standard-five/base-grades.json)

The full-document loop completed 16 optimizer updates on four inputs of 158,281–232,749 tokens. Training loss fell on every input. It earned zero supported answers in either held novel at both output caps and lost one short answer relative to its parent. The registered rule retained the update-576 standalone checkpoint. Its full-document child and both final optimizer states remain independently restorable. [Selection](docs/measurements/middle-depth/direct-decision.json) · [All eight book grades and costs](docs/measurements/middle-depth/document-review/direct-child/scored.json) · [Complete child checkpoint](research/results/middle-depth-full-document/changes.json) · [Replayed native optimizer update](docs/measurements/middle-depth/full-fit-resume-replay.json)

The installed benchmark reproduced all 116 registered trajectories across four distinct, non-overlapping model processes, with 56 actual callbacks. At 512 generated tokens the loop solved 5/27 openings and Base solved 2/27. Each missed both own-history follow-ups. [Native installed traces and independent checks](docs/measurements/middle-depth/standalone/selected-benchmark/audit.json) All 48 primary full-book requests are complete. At 512, Base answered the original and neutral Anne questions, scoring 2/6 openings across both novels. The loop scored 0/6. The loop correctly abstained on both unanswerable Anne versions at both allowances. Base timed out its token budget on both. Neither model executed the requested calculator on an own-history or shared-history full-book follow-up. [Every source, timing and outcome](docs/measurements/middle-depth/direct/primary-books.json) Both offline installed models reproduced both published-edition book turns, taking 610.5 seconds for Base and 574.6 seconds for the loop across both turns. [Installed full-book replay](docs/measurements/middle-depth/standalone/selected-benchmark/cold/pair.json) On the eight selected short openings, raising the generated-token allowance from 512 to 4,096 fixed one Base bridge answer after 8.6 seconds and zero loop answers. Both models still had zero correct openings by eight seconds. Own-history and shared-history follow-ups remained 0/2 for each model. [All short headroom transitions](docs/measurements/middle-depth/headroom/short-outcomes.json) Use the project virtual environment and check `python -m loopqwen resources` before resuming. [Installed run commands](docs/STANDALONE_MIDDLE.md#benchmarking-the-selected-standalone-pair)

The 4,096-token full-book comparison finished all 22 enrolled requests. Every correctness grade matched its 512-token counterpart. On the five selected openings Base scored 1/5 and the loop 0/5. The loop correctly abstained on both unanswerable editions. Both models missed both own-history and both shared-history calculator follow-ups. [Paired responses, time and memory](docs/measurements/middle-depth/headroom/document-outcomes.json)

## What the errors locate

The public five-benchmark panel shows 12 Base misses fixed and 10 Base successes lost. On ARC-Challenge three of the six losses also switched from correct to incorrect under unnormalized likelihood: relative motion, an energy transformation and the number of distinct elements in a formula. The sample supports tests of relation and operation selection on other material. Keep the 250 public items evaluation-only. [Per-item score transitions](docs/measurements/middle-depth/direct/repair-evidence.json)

The full-document fit has now completed 62 short free-generation requests. It scored 4/27 openings at each cap (four chat, zero reasoning and zero tools), versus the update-576 parent's 5/27 at each cap. At 512 it gained one rehearsal message, lost one archive decision and lost one parcel clarification. These results fail the short preservation requirement for retaining the new update. On both Anne editions the child rounded the later age to sixteen. On both McTeague editions it answered with the publisher’s royalty notice. [Masked short grades](docs/measurements/middle-depth/review/direct-full-fit/grades.json) · [Masked document judgments](docs/measurements/middle-depth/document-review/direct-child/grades.json)

The book and tool failures share a specific pattern. The parent retrieved the two ages in both editions of Anne but gave neither requested difference. On the tile invoice the full-document child executed a valid calculation on the wrong operands, then carried the resulting 126 into its next calculation. Sixty of 72 tool training examples already supplied a provider response. For a future training comparison, use fresh source tasks that begin before the first action, vary the requested operation on the same operands, execute the call and verify both the delivered answer and the next turn. Keep ordinary chat and general reasoning in the preservation measurements. The existing bounded learner-history correction also missed. [Training-format audit](docs/measurements/middle-depth/training-format-audit.json) · [Exact original invoice trajectory](docs/measurements/middle-depth/short/direct-full-fit/512/loop/tiles-original.json.gz) · [Book fact and answer audit](docs/measurements/middle-depth/parent-evidence-recall.json)

Replaying all 61 recorded provider observations reproduced each value or error. A separate reading of the delivered quantities on the two arithmetic sources found that Base gave the correct number on all six opening variants. Both the update-576 loop and its full-document child gave the correct number on zero. All three scored zero on these six executed tasks under the registered rule. For the original ink request, Base attempted to submit written equations for 16 bottles to the calculator, which rejected them. The update-576 loop submitted a valid expression for four bottles. This distinction locates a loss of operand grounding as well as a call-format failure. The six variants come from only two sources. [Live callback replay](docs/measurements/middle-depth/direct/callback-replay.json) · [Visible answers and source-linked quantities](docs/measurements/middle-depth/direct/quantity-review.json)

Across these six requests, each loop checkpoint submitted six executable first calculations and subsequently delivered zero correct quantities. Base submitted five rejected first calculations and omitted the sixth call. Testing the unchanged first submissions against the optional equality-checking calculator recovered one Base calculation and no additional loop result. This isolates a call-format issue for Base. The loop already produced valid calculator syntax on all six. [First calls, expressions and actual calculator results](docs/measurements/middle-depth/direct/first-calculations.json)

With the same update-576 weights, one pass solved 10/27 short openings, two passes solved 5/27, and three passes solved 3/27. Untouched Base solved 2/27. Capped mean time to correct was 5.23, 6.65, 7.17 and 7.58 seconds respectively, counting every failure at eight seconds. Going from one pass to two lost five answers and gained none. The third pass lost another two without a gain. No pass count solved both versions of a hard source or a tool follow-up. The registered short-depth hypothesis closed on these inputs. The five second-pass losses spanned four of nine source groups. The source-stratified exploratory 95% bootstrap interval for the second-pass change was −29.63 to −7.41 points. The two-sided source sign test was 0.125, reflecting four non-tied sources. On the same 250 standard items, one pass scored 153, two passes scored 150 and untouched Base scored 148. Four second-visit repairs came with seven losses (−1.2 points, paired 95% interval −4.0 to +1.2). Ten of the twelve two-pass gains over Base were already present at one pass. The second visit lost four ARC-Challenge answers without fixing one. [All standard-score transitions and native serving cost](docs/measurements/middle-depth/standard-five/depth-result.json). [Source-cluster sensitivity](docs/measurements/middle-depth/direct/short-depth-uncertainty.json) On the complete Anne book both pass counts recalled the two ages in the original. On the edit, one pass added an unsupported age and moved the correct age into the future. Two passes faithfully reported the changed age in 301.1 seconds cold versus 264.0 for one pass. Neither pass count completed the subtraction on either edition. This qualifies a local benefit for changed-fact recall on one source. [Full trajectories, scores, physical histories and timings](docs/measurements/middle-depth/direct/book-recall-depth.json) [Full-book decision rule](research/diagnostics/middle-depth/book-recall-depth.md) [Frozen decision rule](research/diagnostics/middle-depth/short-depth-probe.md) · [All within-checkpoint transitions](docs/measurements/middle-depth/direct/short-depth-probe.json)

The 12 fitted first-action targets all came from TAT-QA financial tables across 11 source groups. Executing every target reproduced a valid arithmetic result. Every multiplication in these openings was a previous result times 100, used five times. None exercised multiplying two source quantities as required by the held invoice scenarios. All 12 database targets followed earlier provider output. This narrows the training-coverage diagnosis while leaving the cause of any individual failure open. [All initial programs and returned exact values](docs/measurements/middle-depth/direct/training-first-actions.json)

The selected two-model recall replication has six frozen complete technical-manual inputs at 145,642–145,645 and 160,728–160,732 tokens. Independently reconstructed reference calculations change from nine to five build slots in GNU Make and reverse the larger file in GNU Tar. Each source also has a neutral edit. Keep the prior book follow-ups, installed checks and longer-generation work first under the registered time ceiling. [Protocol](research/diagnostics/middle-depth/manual-recall.md) · [Exact token hashes and reference calculations](research/diagnostics/middle-depth/manual-openings.json)

The single alternative keeps the trained parent's first pass, reads the intact layer-15 evidence with a 41,984-parameter controller and then runs the eight remaining decoder layers. Both read counts exactly reproduced the parent's logits at initialization on the registered probe. A real 548-position target produced finite gradients in 0.424 seconds, with a peak of 5.61 GB MLX. The 84-turn fitting set adds 24 verified opening calculations across original and edited word problems, six first-action file lookups, their actual deliveries and 24 unrestricted preservation turns. The stopping decision requires a complete additional changed-evidence source and retention of the supported opening count. [Native profile](docs/measurements/middle-depth/middle-read/profile.json) · [Source checks](research/sources/middle-read/source-checks.json) · [Frozen generation comparison](research/diagnostics/middle-depth/middle-read-early.md)

The middle-read alternative closed after 84 native updates. Two reads solved 4/27 short openings versus 2/27 for one read, 5/27 for the selected four-layer parent and 2/27 for untouched Base. The second read fixed the published and edited rehearsal messages from one chat source. It also lost a shared-history tile follow-up that one read solved with a real calculator call. Neither depth solved an original-and-changed reasoning or tool source by eight seconds or observed a correct invoice result in six openings. All 23 provider observations replayed. The standalone two-read model reproduced both cold tile turns, including two callbacks. Fitting, including restart diagnosis, cost 57.23 worker-seconds. The trained controller and both optimizer checkpoints are retained. The missed gate closes the second epoch, a confirmation run, a second seed and additional architectures for this branch. [Source-level outcomes and time](docs/measurements/middle-depth/middle-read/early-decision.json) · [Checkpoint and decision](research/results/middle-read-0084) · [Standalone and training restoration](docs/STANDALONE_MIDDLE.md#restoring-the-trained-middle-layer-evidence-reader)

## Earlier research

The [archived handoff at 2c01ce5](https://github.com/lukifer23/LoopQwen-MLX/blob/2c01ce585b6216f9cbd8a505b55010854f99c98d/RESEARCH_GOAL.md#historical-handoff) preserves earlier decisions, costs and restart commands as they stood when those studies ran.
