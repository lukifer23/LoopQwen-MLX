# LoopQwen v2 development results

**Verdict.** Both prespecified development screens missed. The first fit gained 6.25 points and the targeted correction lost 9.72 points on disjoint sources. The second visit failed its separate test twice. The study stopped before spending any confirmation budget.

## First screen

Update 986 scored **27.08%** across the six families. Untouched Base scored **20.83%**. The paired gain was **6.25 points** (95% interval −16.67 to +27.08), below the registered eight-point development threshold. The point estimate of relative lift was 30%, with a paired interval from −53% to +300%. The models each finished one of four real tool jobs. K2 gained the gills and printing questions, mugs and tanks reasoning problems, stamp calculation and uniqueness query. Base alone completed the quiet-room chat, trail lookup, both load-limit variants, original bay assignment and typed-data task. K2 gained one tool source and zero material-edit document sources. The first fit therefore qualified for the single targeted correction. [Paired decision with all fixes and losses](measurements/loopqwen-v2/dev/base-k2/decision.json)

| Family | Base | K2 | Difference in percentage points (paired 95% interval) |
|---|---:|---:|---:|
| Knowledge | 0% | 50% | +50 [0, +100] |
| Reasoning | 0% | 50% | +50 [0, +100] |
| Chat | 25% | 0% | −25 [−75, 0] |
| Executed tools | 25% | 25% | 0 [−75, +75] |
| Documents | 50% | 12.5% | −37.5 [−75, 0] |
| Code and structured data | 25% | 25% | 0 [−75, +75] |

Each row has four independent sources. Original and edited documents share a source. Zero-Base families are ineligible for relative breadth. With only four sources per family, these intervals describe a development screen. Across all 28 openings the warm totals were 194.72 seconds and 13,271 generated tokens for Base, versus 26.04 seconds and 1,318 tokens for K2. Base spent 10,452 tokens inside thinking spans and K2 spent 36, counting generated whitespace. Mean time to correct with failures charged their full deadline was 12.03 versus 11.22 seconds. [Paired item scores](measurements/loopqwen-v2/dev/base-k2/scores.json) · [Timing, memory and truncation](measurements/loopqwen-v2/dev/base-k2/decision.json)

The evidence-to-operation failure appeared in both directions. Given four timesheet entries, K2 recited all four, then subtracted Mila’s Monday hours from her Tuesday hours. On the original timesheet it computed the two correct totals and stopped before identifying the winner and margin. Across eight document openings, the descriptive masked review found the needed facts in five K2 generations and all eight Base generations. The right operation appeared in two and five respectively, with the right operands or condition in one and five. Only the supported visible answer earned credit. Supplying both models the verified facts yielded 3/8 supported document answers for K2 and 4/8 for Base. Supplying the verified tool observation yielded 1/4 supported opening deliveries for K2 and 3/4 for Base. [Document-stage judgments](measurements/loopqwen-v2/dev/base-k2/document-stages.json) · [Common-observation comparison](measurements/loopqwen-v2/dev/observation/intervals.json)

On the rental job K2 correctly calculated `17*6`, received 102 and described the total as a nightly rate. On the fabric job it used `23-9*23`, received −184, delivered −184 metres and used that value to return −736 on the follow-up. Base recovered from an invalid multiplication sign and delivered 103 metres followed by 412 dollars. Its successful first call used the three literal steps `9*14`, `126-23`, `103`. The frozen operand-intervention scorer rejected that call because its final literal stays fixed when an input changes. Crediting that numerically correct chain would move Base from one to two complete jobs and reduce the observed macro advantage to 2.08 points. Both readings miss the gate. [All calls and replayed responses](measurements/loopqwen-v2/dev/base-k2/tool-stages.json) · [Full Base fabric conversation](measurements/loopqwen-v2/dev/base/512/fabric-original.json.gz) · [Full K2 fabric conversation](measurements/loopqwen-v2/dev/k2/512/fabric-original.json.gz)

The natural chat item asked for a one-sentence apology for missing dinner, then changed it to a thank-you. Base opened with “I apologize for missing the group dinner.” On the follow-up it implied it had attended. K2 opened with “Sorry about missing the group dinner, I had to work on a project.” It invented the project, then handled the change with “Thank you for inviting me to the group dinner.” Neither completed both turns. [Prompt, replies and masked rubrics](measurements/loopqwen-v2/dev/base-k2/masked.json)

At identical update-986 weights, the strict edited-document and tool diagnostic went from **25% at K1 to 12.5% at K2**, a change of −12.5 points [−37.5, 0]. K1 applied the edited five-day extension to the twelve-day permit and answered 17. K2 answered 15. The second visit fixed no strict case. Ordinary macro was unchanged. K1 used 22.50 seconds across the screen and K2 took 26.04 seconds. The trained K2 effect on probe logits was measurable at 0.0662 RMS. [Same-weight paired decision](measurements/loopqwen-v2/dev/k1-k2/decision.json) · [Physical visit audit](measurements/loopqwen-v2/trained-audit/screen.json)

## Targeted correction

The fixed correction reached update 676. The six-family macro was **25.00% for K2 versus 34.72% for Base**, a change of **−9.72 points** (paired 95% interval **−23.61 to +2.78**). Relative lift was −28% [−60%, +14.29%]. The same-deadline scores were identical to the full-budget scores. There were 28 independent sources, 34 openings, six tool jobs and twelve original/edited document variants. K2 completed one tool job, Base two. K2 gained zero complete tool sources or edited-document sources and met the prespecified ordinary-preservation screen. These results close the correction under the registered rule. [All source transitions, intervals and costs](measurements/loopqwen-v2/correction/base-k2/decision.json) · [Paired item scores](measurements/loopqwen-v2/correction/base-k2/scores.json)

| Family | Sources | Base | K2 | Difference in percentage points (paired 95% interval) |
|---|---:|---:|---:|---:|
| Knowledge | 4 | 25% | 50% | +25 [0, +75] |
| Reasoning | 4 | 25% | 0% | −25 [−75, 0] |
| Chat | 4 | 50% | 25% | −25 [−75, 0] |
| Executed tools | 6 | 33.33% | 16.67% | −16.67 [−50, 0] |
| Documents | 6 | 25% | 8.33% | −16.67 [−33.33, 0] |
| Code and structured data | 4 | 50% | 50% | 0 [0, 0] |

K2 alone named the gas in soda water. Base alone explained the bead problem, asked for the station and destination, selected the edited dispatch order, applied the edited team penalties, and returned the replacement battery pack. The two arms passed the same structured/code tasks. Family estimates describe their measured development sources and have limited precision. [Masked replies and rubrics](measurements/loopqwen-v2/correction/base-k2/masked.json)

For the freight invoice, K2 sent `7*16+9`, received 121, and answered “121 dollars.” Asked to split that invoice, it sent `121/2`, received the exact fraction and answered “121 dollars each.” The task required subtracting the flat discount and delivering 51.50 dollars per branch. Base described the correct initial total of 103 but sent equation strings which the real calculator rejected. On the station request, K2 invented a road and parking-lot entrance. Base asked for the two missing locations. [Complete tool exchanges with re-executed callbacks](measurements/loopqwen-v2/correction/base-k2/tool-stages.json) · [Full K2 freight trajectory](measurements/loopqwen-v2/correction/k2/512/freight-original.json.gz) · [Full Base freight trajectory](measurements/loopqwen-v2/correction/base/512/freight-original.json.gz)

On the 12 unassisted document openings, the descriptive review found the necessary facts in 12 Base and four K2 generations, the requested relation in 12 and four, and the right operands or condition in 11 and two. Base completed three supported visible answers, K2 one. With identical verified facts supplied, Base completed 7/12 and K2 1/12. Supplying the correct tool observation yielded 4/6 and 3/6 supported opening deliveries. These interventions bypassed earlier stages and did not earn a complete tool job. [Stage-level document audit](measurements/loopqwen-v2/correction/base-k2/document-stages.json) · [Verified-observation scores](measurements/loopqwen-v2/correction/observation/intervals.json)

Across all openings, Base took 229.90 warm seconds, generated 14,653 tokens and used 12,503 thinking tokens. K2 took 32.30 seconds, generated 1,574 tokens and used 384 thinking tokens. Median time to first token was 41 versus 49 ms. Mean deadline-charged time to correct was **11.95 seconds for Base and 12.30 for K2**. Peak resident MLX allocation was 1.67 GiB for both to two decimal places. The receipt also gives per-turn prefill through first token, decode, callbacks, cold loads, budget truncations and deadlines. [Native cost distributions](measurements/loopqwen-v2/correction/base-k2/decision.json)

At the same correction weights the strict diagnostic fell from **16.67% at K1 to 8.33% at K2**, a change of **−8.33 points** [−25, 0]. K1 identified the team with 23 raw points and one fault and correctly gave 21 adjusted. K2 called 23 its adjusted score. The second visit had zero strict fixes, unchanged ordinary macro and a negative common-deadline change. Warm time rose from 27.55 to 32.30 seconds. The physical computation changed probe logits by 0.0432 RMS, using 28 cache slots at K2 and 24 at K1. [Same-weight outcomes](measurements/loopqwen-v2/correction/k1-k2/decision.json) · [Trained replay and cache audit](measurements/loopqwen-v2/trained-audit/correction.json)

## Gate disposition

| Registered question | Verdict |
|---|---|
| Native qualification, fidelity, restart, real visits and callbacks | Passed for both depths. Both fitted K2 exports were rebuilt byte for byte. |
| First development screen | Missed macro, tool-source and changed-document gates. One targeted correction permitted. |
| Correction development screen | Missed the same three gates. The two-miss stop fired. |
| Same-weight recurrence | Missed the strict gain, positive paired lower bound and deadline advantage at both checkpoints. Ordinary preservation passed. |
| Primary absolute, relative, breadth, family-loss, tool and deadline gates | Unresolved. The registered prerequisite closed the sealed evaluation. |
| Expanded public parity, ARC-Challenge inspection, IFEval, DROP and 1,024-token robustness | Enrolled and unscored. |
| Longer-document transfer, second-seed confirmation and replication | Closed before dispatch. |

The initial document prompts measured 48–63 tokens on the first screen and 64–76 on the correction. No stage tested transfer to complete 2K-token or longer documents. The strongest positive product estimate was the first fit’s 6.25-point development gain, with substantial paired uncertainty and zero additional supported material edits. The two screens used different sources and cannot estimate a correction-versus-first-fit treatment effect. A future experiment could hold the verified operand roles fixed and supervise both the operation and the visible final result on independently varied quantities, including discount direction, division and error propagation into the next turn. Score only complete answers on fresh source groups before expanding. The present branch is closed. [Research handoff](../RESEARCH_GOAL.md#v2-research-handoff) · [Registered stop rule](../research/diagnostics/loopqwen-v2/registration.md)

## Reproduce and inspect

The initial checkout and v1 paper tag are `e1385b781824865b59c2ce075ca8e9bd39f50adb`. The v2 archives preserve update 986 and update 676 with optimizer state, data order and RNG cursor. Their independently restored K2 bundles each matched all 15 exported files. Installed offline CLI replays reproduced both exchanges of the fabric and freight jobs, including all generated tokens, calls and actual observations. [Run and restore guide](LOOPQWEN_V2.md) · [First CLI pair](measurements/loopqwen-v2/cli/screen-pair.json) · [Correction CLI pair](measurements/loopqwen-v2/cli/correction-pair.json) · [Checkpoint rotation and storage](STORAGE.md)

The 35 native worker attempts used **4,035.51 seconds (1.12 hours)** of the 24-hour ceiling. Qualification and pilot took 170.36 seconds, fitting and teacher targets 2,763.41, development 809.20, confirmation zero and offline verification 292.55. The ledger includes the deliberate training restart, one corrected cache-audit error and three memory-pressure stops during test verification. Running heavyweight CLI tests in separate processes allowed all 33 affected tests across nine modules to finish with the guards active. Storage maintenance and paper rendering are CPU filesystem work outside the native-worker ledger. [Settled worker manifest](measurements/loopqwen-v2/worker-manifest.json) · [Test receipts](measurements/loopqwen-v2/tests) · [Machine-readable final verdict](measurements/loopqwen-v2/study-decision.json)
