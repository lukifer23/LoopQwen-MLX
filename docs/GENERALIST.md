# Generalist training on the M3 Pro

The active comparison is one locally trained recurrent Qwen3.5-0.8B against untouched Qwen3.5-0.8B-Base. The first fit starts directly at Base revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. It has no instruction-model initialization or task router. It trains 4,669,441 parameters, including rank-16 adapters across the last twelve layers and the residual scale of a second visit to attention layer 19. Both visits use the same layer weights and independent KV history. The second residual starts at zero. Both models use the native Qwen hybrid decoder. An observed four-token initialization probe matched the complete stock BF16 logits exactly.

Training uses 12,288 distinct tokenized requests or prose continuations, 2,233,587 input tokens and 534,745 supervised target tokens. Eight source families supply 1,536 examples apiece. The reported source counts and source hashes accompany the corpus recipe. The stock tokenizer renders ordinary user messages with thinking enabled. Human-authored or independently annotated targets include instruction responses, worked math, open-domain reading, conversations and table answers. The source-annotated SmolTalk rows use the complete visible first answer. The 64 prose books provide 1,536 windows. The first checkpoint at 768 examples consumed 280.52 synchronized optimizer seconds across 384 two-example updates. Base initialization, training data, and fit budget are distinct from the earlier 480-example procedure conversion. [Design and stop rules](../research/diagnostics/generalist/study.json) · [Counts and source identities](../research/diagnostics/generalist/training.json) · [Fitting records](measurements/generalist/fit)

The frozen development panel contains 224 distinct source groups in seven domains. Confirmation contains 160 groups each in six domains and all 41 remaining unique FOLIO premise sets in the seventh. Two additional datasets contribute 160 transfer groups each. Report pages from the same company and year count as one financial source. The ordinary-prose and multiple-choice likelihood checks operate without the chat template. Results of historical evaluations on these public data are open development evidence. Pretraining overlap cannot be excluded. For the new fit, the data builder checks prompt identities and rejects evaluation inputs with shared training-prompt windows. The 32-token block index guarantees detection of a shared exact 39-token span. [Enrollment](../research/diagnostics/generalist/panels.json) · [Independent language-modeling and discrimination protocol](../research/diagnostics/generalist/retention.json)

Generate, resume, and evaluate from the checkout using the locked environment. The fit command resumes the exact local optimizer state. Portable adapter deltas are separate from the content-addressed generation store. Batched model decoding and fitted parameter updates use MLX. The isolated standard-five environment provides its pinned IFEval strict checker and requires `langdetect==1.0.9` and `immutabledict==4.2.1`. Capped answers count as unfinished in the primary job score. Decoded token IDs, complete text, visible delivery, elapsed time, peak memory and the alternative answer-extraction diagnostic are retained per release.

```sh
.venv/bin/python -m scripts.generalist_material
.venv/bin/python -m scripts.generalist_panel
.venv/bin/python -m scripts.generalist_retention build
.venv/bin/python -m scripts.generalist_fit --until 768
.venv/bin/python -m scripts.generalist_evaluate seed-12031-768 development
.venv/bin/python -m scripts.generalist_evaluate base development
.venv/bin/python -m scripts.generalist_score seed-12031-768 development
.venv/bin/python -m scripts.generalist_score base development
.venv/bin/loopqwen generalist --weights adapters/generalist/seed-12031-768.safetensors --prompt "Explain how to compare two estimates that use different units."
```

## First development result

At 768 training examples the student scored 86/224 against 19/224 for untouched Base under the registered exact-delivery metric. The paired gain was 29.9 percentage points (95% interval 24.1 to 35.7). A content screen that accepts the reference inside a longer answer narrowed the gap to 18.3 points (12.1 to 24.1). On story comprehension alone, the 27/32 versus 0/32 exact result became 29/32 versus 25/32. The screen can also credit an answer that mentions the reference while making a different claim. [Raw answers](measurements/generalist/generation/development/thinking/batch-8) · [Paired outcomes](measurements/generalist/comparison/development/thinking/seed-12031-768.json)

The student lost three exact financial-report answers, one school-math answer and four instruction-following answers on net, each out of 32. Plain continuation loss rose from 3.066 to 3.252 nats/token across eight books and from 1.699 to 1.845 across 27 documentation chapters. Both increases exceeded the 0.10 retention margin. The 4-bit student generated 18,286 tokens in 95.5 seconds and BF16 Base generated 67,752 in 280.2 seconds across batches of eight. Precision, generated length and training all differ in this timing comparison. The release missed the broad quality gate. [Base retention](measurements/generalist/retention/base.json) · [Student retention](measurements/generalist/retention/seed-12031-768.json)

Reading both visible answers for each of the 32 stories, with the model labels hidden, gave 32 supported student answers and 26 Base answers. Five of the latter came before an output cap. One correct identification came with a contradicted explanation. A single automated reviewer made these judgments. The original answers and their SHA-256 identities accompany the judgments. Decoder throughput in the batched comparison was 267.9 versus 266.7 tokens/s including stop tokens. The student spent less time answering chiefly because it emitted fewer tokens. [Item-level reading review](measurements/generalist/content/development/reading-review-768.json) · [Development report and figure](../paper/generalist/generalist.pdf)

The next fit continues the 3,072-example student with a fresh AdamW state. The new corpus has 8,192 rows and 745,453 annotated target tokens. It includes 1,024 financial tables with executable arithmetic and 1,024 new mathematics questions with checked intermediate equalities, together with entailment, science explanations, longer writing, broad rehearsal and plain language. The native trainer teaches from a frozen instruction sibling's distribution on supervised inputs and from frozen Base on prose. The answering model receives neither model's hidden states or weights at deployment. [Second-stage design](../research/diagnostics/generalist/distillation.json) · [Data counts and hashes](../research/diagnostics/generalist/distill-data.json)

The finance development audit found two substantial disagreements between the publisher's human and executable answers and two smaller rounding disagreements. The human and executable answers to one question were 3,829 and 38,290. The 28 reports passing independent execution and the rounding check supply 112 intervention prompts. These use the cited passage alone, then the annotated program, then a correct or deliberately incorrect calculator result. They support a diagnosis of where a final answer is lost. All 32 original reports remain in the primary score. [Execution checks and intervention cohort](../research/diagnostics/generalist/finance-interventions.json)

Resume the second stage with the following commands. Teacher targets are stored by verified 128-example batch. The same fit command resumes the saved optimizer. The normal CLI accepts the portable adapter release.

```sh
.venv/bin/python -m scripts.generalist_fit --until 3072
.venv/bin/python -m scripts.generalist_field
.venv/bin/python -m scripts.generalist_distill_data
.venv/bin/python -m scripts.generalist_distill teacher --until 1024
.venv/bin/python -m scripts.generalist_distill fit --until 1024
.venv/bin/python -m scripts.generalist_evaluate distilled-12031-1024 development
.venv/bin/python -m scripts.generalist_score distilled-12031-1024 development
.venv/bin/python -m scripts.generalist_content distilled-12031-1024 development
.venv/bin/python -m scripts.generalist_compare distilled-12031-1024 development
```

## Four times the original exposure

After 3,072 examples and 1,536 updates, the first lineage had seen 552,481 input tokens and 131,371 supervised targets. Training took 1,098.48 optimizer seconds cumulatively. Exact delivery fell from 86/224 to 81/224 on the same requests. Thirteen answers improved and 18 previously correct answers failed. The inventory-change question from the Zimmer report now received the correct 270.1 million answer. Net school mathematics fell from four correct to two. At 107.37 batch seconds the release remained faster than Base's 280.16 seconds. The paired exact gain over Base was 27.68 points (95% interval 21.88 to 33.04), and the content screen gave 15.63 points (9.38 to 21.43). More exposure to this unchanged mixture failed to repair the weakest domains. The next fit adds verified numerical operands, broader explanatory supervision, and soft targets. [Paired comparison](measurements/generalist/comparison/development/thinking/seed-12031-3072.json) · [Portable weights and training identity](../adapters/generalist/seed-12031-3072.json) · [Verified optimizer generations and resume command](measurements/generalist/recovery/12031-3072.json)

The training sources include human annotations and synthetic responses from separately published mixtures. The distillation and preference builders preserve these distinctions. [Source attribution](../research/licenses/GENERALIST-SOURCES.md)

## Consequence of changing the supervision

The first 1,024 distillation updates consumed 269.26 learner seconds. Preparing the teacher distributions took another 94.88 seconds for 46,518 positions and 12,058,468 saved bytes. Exact deliveries fell from 81/224 for the parent to 70/224. School mathematics rose from two to five and instruction following from five to seven, while commonsense fell from 20 to 12 and financial reports from one to zero. On the inventory question the model identified the correct operands and generated an incorrect subtraction, “527.7 - 257.6 = 170.1”. The parent had delivered 270.1. [Raw paired results](measurements/generalist/comparison/development/thinking/distilled-12031-1024.json) · [Teacher agreement with published tokens](measurements/generalist/teacher-audit/1024.json) · [Release and independently verified resume state](measurements/generalist/recovery/distilled-12031-1024.json)

| Deployed weights | Precision | Books, nats/token | Documentation, nats/token |
|---|---|---:|---:|
| Untouched Base | BF16 | 3.066 | 1.699 |
| Untouched Base | int4 | 3.212 | 1.814 |
| 3,072-example parent | int4 | 3.231 | 1.846 |
| Distilled, 1,024 updates | int4 | 3.227 | 1.844 |
| Same distilled weights | int8 | 3.093 | 1.735 |

Holding the distilled weights and the 8,960 target tokens fixed, int8 reduced loss by 0.134 on books and 0.110 on documentation compared with int4. Relative to BF16 Base the int8 penalties were 0.027 and 0.036, respectively. This release clears the 0.10 ordinary-prose margin at int8. At int8 this same release subsequently scored 86/224 in 129.67 seconds, including 8/32 on school math and 14/32 on the instruction checker. Finance remained at 0/32. [Per-item losses and closed-book discrimination](measurements/generalist/retention)

The paired 95% bootstrap intervals for the int8 student's penalty versus BF16 Base were 0.012 to 0.043 nats/token on books and 0.029 to 0.042 on documentation. Resampling used eight whole books and 27 whole chapters. On the 32 first-turn reading requests, the publisher's token-F1 measure gave 24.33 for Base, 91.83 at 768 examples, 76.85 at 3,072, and 72.14 after the first distillation stage. These are reduced-panel scores. The reading-content audit above measures whether long answers convey the correct proposition. [Source-clustered retention intervals](measurements/generalist/retention-effects) · [Publisher scoring on actual deliveries](measurements/generalist/coqa/development/thinking) · [CoQA evaluation protocol](https://stanfordnlp.github.io/coqa/)

## Reproducing the training inputs and installed command

The source verifier checks 121 inputs totaling 650,660,187 bytes. Each upstream download has an expected digest and byte count. The published five-task harness regenerates its own requests. Three inputs consisting of a book, a documentation chapter and the FinQA development file were also restored into an empty directory and matched the original bytes. Locked standard-five dependencies supply the independent grading environment. The NLTK Punkt tables are used by its strict instruction checker. [Input locations and pins](../research/diagnostics/generalist/upstream-inputs.json)

```sh
uv sync --locked --group data
uv venv --python .venv/bin/python data/standard-five/env
uv pip install --python data/standard-five/env/bin/python 'lm-eval==0.4.13' 'langdetect==1.0.9' 'immutabledict==4.2.1'
data/standard-five/env/bin/python -m nltk.downloader punkt_tab
.venv/bin/python -m scripts.generalist_sources --restore
.venv/bin/python -m scripts.generalist_material
.venv/bin/python -m scripts.generalist_panel
.venv/bin/python -m scripts.generalist_retention build
.venv/bin/python -m scripts.generalist_field
.venv/bin/python -m scripts.generalist_distill_data
```

A fresh sparse checkout reproduced the two training corpora and all five evaluation files byte for byte. Its inputs were 122 verified source files, including the upstream field panel, and the pinned local tokenizer. The five generation commands took 26.22 seconds together. Run `.venv/bin/python -m scripts.generalist_clean_inputs` to repeat the check. [Per-file hashes, checkout revision and timings](measurements/generalist/clean-inputs.json)

To install the inference command in an independent environment using the release wheel, run the following from the checkout. The dataset and research tools use the project environment. The installed command uses the ordinary runtime dependencies and resolves the same pinned Base snapshot.

```sh
uv build --wheel --out-dir outputs/generalist-wheel
uv export --locked --no-dev --no-emit-project --format requirements-txt --output-file outputs/generalist-wheel/requirements.txt
uv venv --python .venv/bin/python outputs/generalist-demo-env
uv pip install --python outputs/generalist-demo-env/bin/python --link-mode clone --require-hashes -r outputs/generalist-wheel/requirements.txt
uv pip install --python outputs/generalist-demo-env/bin/python --no-deps outputs/generalist-wheel/loopqwen-0.1.0-py3-none-any.whl
outputs/generalist-demo-env/bin/loopqwen generalist --bits 8 --weights adapters/generalist/distilled-12031-1024.safetensors --prompt-file request.txt
```

On 64 financial and school-math requests, a post-hoc check replayed a completed model answer when it contained a whole arithmetic expression or repeated the amount from the last whole expression in its reasoning. It used only the displayed operands, units and decimal places. The first distilled model exposed 13 eligible equations, all on financial requests. Replaying them repaired three final answers and spoiled zero, increasing the combined score from 5/64 to 8/64. Two rescues required converting the model's ratio to a percentage. The third corrected the Zimmer inventory subtraction. The earlier 768-example and 3,072-example models exposed four and eight equations, respectively, with zero rescues. Untouched Base exposed zero under this rule. These results bound the observed benefit of this particular postprocessor on development. [Inputs, equations, units and paired decisions](measurements/generalist/calculation-audit)

## The 4,096-update release

The second-stage learner consumed 1,083.82 optimizer seconds for 4,096 examples and 225,449 supervised positions, including 183,994 with teacher probabilities. Each of eight families supplied 512 examples. The teacher took 378.75 seconds across the full horizon. Its 47,701,948-byte targets are separate from the 18,692,941-byte serving delta. The additional attention visit's learned residual multiplier was 0.0030. A fresh process rematerialized the two live optimizer generations at steps 3,968 and 4,096, read the optimizer step from each tensor file and matched the last delta with the release. [Portable release identity](../adapters/generalist/distilled-12031-4096.json) · [Recovery verification](measurements/generalist/verified-resume/distilled-12031-4096.json)

| Operating point | Exact deliveries / 224 | Capped / 224 | Batch seconds | Correct jobs/minute |
|---|---:|---:|---:|---:|
| Untouched Base, BF16 | 19 | 164 | 280.16 | 4.07 |
| Distilled 4,096, int4 | 66 | 63 | 124.92 | 31.70 |
| Same release, int8 | 77 | 42 | 146.60 | 31.51 |

Changing only deployment precision rescued 30 answers and spoiled 19. The paired 95% interval for the 4.91-point net gain ranged from −1.34 to 10.71 points. The int8 model gained 25.89 points against BF16 Base (20.08 to 31.70) on exact completion. The content screen gave 16.52 points (10.27 to 22.32). Five domains improved and school math tied at 5/32. Financial reports scored 2/32 versus 3/32, a 3.125-point loss against the 3-point maximum. Base also beat int8 on the separate ARC-Challenge discrimination panel, 25/50 versus 20/50. The prose penalties of 0.020 and 0.042 nats/token passed their respective 0.10 margins. The registered precision rule selected int8. The development quality gate remains open. [Paired precision results](measurements/generalist/comparison/development/thinking/distilled-12031-4096-q8-vs-distilled-12031-4096.json) · [Base comparison](measurements/generalist/comparison/development/thinking/distilled-12031-4096-q8.json) · [Paired retention and discrimination](measurements/generalist/retention-effects/distilled-12031-4096-q8-vs-base.json)

In three clean, offline CLI invocations the model correctly announced the revised meeting date and room, and reported that the repair date was missing. For four speakers sharing a 90-minute booking after 12 minutes of setup and 18 minutes of cleanup, it computed the available time as 54 minutes and answered 13.5. The correct result is 15. The three processes took 4.54, 1.86 and 1.52 seconds including launch and model loading. Each user prompt, final answer, raw thought and weight digest is available. [Installed command results](measurements/generalist/installed/distilled-12031-4096-q8.json)

Reproduce the release and score both serving precisions with the following commands. The first two resume the original training lineage. Regenerating an older evaluation requires only the corresponding portable adapter and pinned Base.

```sh
.venv/bin/python -m scripts.generalist_distill teacher --until 4096
.venv/bin/python -m scripts.generalist_distill fit --seed 12031 --until 4096
.venv/bin/python -m scripts.generalist_recovery distilled-12031-4096
for arm in distilled-12031-4096 distilled-12031-4096-q8; do
  .venv/bin/python -m scripts.generalist_evaluate "$arm" development
  .venv/bin/python -m scripts.generalist_score "$arm" development
  .venv/bin/python -m scripts.generalist_content "$arm" development
  .venv/bin/python -m scripts.generalist_compare "$arm" development
  .venv/bin/python -m scripts.generalist_retention "$arm"
done
.venv/bin/python -m scripts.generalist_figure trajectory paper/generalist/training-trajectory.pdf
.venv/bin/python -m scripts.generalist_installed distilled-12031-4096-q8
```

A paired diagnostic replayed the same generated prefix when an eight-token phrase recurred three times in the last 64 tokens of reasoning. The comparison either continued normally or inserted the native close-thought delimiter before decoding the remaining answer. On int8, the trigger caught 28/224 traces. Closing thought rescued two and spoiled two, reduced capped continuations from 23 to 15, and consumed 4,404 versus 5,683 suffix tokens. The natural replay reproduced 26/28 original token sequences. On one math question the natural answer was the correct 43,200. Ending thought early lost that answer. Base triggered 20 times, with two scored rescues and zero spoils. One of those rescues merely repeated a limerick request and produced no poem. Base natural replay matched 12/20 archived token sequences. The paired natural replay supplies the control for the intervention. These replay times include recomputing the selected prefix. [Candidate branches and costs](measurements/generalist/stall-intervention/distilled-12031-4096-q8) · [Base branches and costs](measurements/generalist/stall-intervention/base)

A model-blinded post-hoc review examined every completed IFEval strict pass for the int8 student and Base. Seven of the student's 11 passes and four of Base's ten had a clear missing deliverable, contradicted instruction, or demonstrable factual error. The published checker assessed title syntax on an explicitly lowercase ad, and counted bullets on a request for three dog names. Both models repeated a dog's name. Some remaining answers had unresolved factual or stylistic questions. The audit preserves official strict flags and records one automated reviewer's reasons for every passing answer. [Item-level audit](measurements/generalist/content/development/instruction-review-4096-q8.json)

## What the second visit contributes

At the identical 4,096-update int8 weights, removing the second attention visit yielded 69/224 exact answers in 145.49 seconds. The full model delivered 77/224 in 146.60 seconds. The extra visit rescued nine answers and spoiled one, a paired gain of 3.57 percentage points (95% interval 0.89 to 6.25). Commonsense gained three answers, school math two, science two and instruction following one. The other three families tied. This isolates inference depth for one fitted seed on development. [Per-family differences, paired intervals and service costs](measurements/generalist/comparison/development/thinking/distilled-12031-4096-q8-vs-distilled-12031-4096-q8-once.json)

## Giving both models 1,024 tokens

On the same 224 prompts, the int8 release delivered 77 exact answers in 235.76 seconds. Base delivered 56 in 447.34 seconds. Extending the allowance raised Base from 19 to 56, including ten correct school-math answers versus the student's five. The student rescued 52 and spoiled 31 relative to long-budget Base. Its exact advantage shrank to 9.38 points (95% interval 1.79 to 16.52). The separate content screen counted 90/224 for the student and 104/224 for Base, a difference of −6.25 points (−13.39 to 0.45). This screen includes lexical tests and has documented false positives. These data rule out an allowance-independent advantage of the magnitude suggested by the short exact score. [Paired long-allowance results](measurements/generalist/comparison/development/thinking-long/distilled-12031-4096-q8.json)

Cutting each long-budget output at its original allowance holds its entire native token trajectory fixed. Extending those exact prefixes rescued 37 Base deliveries and spoiled zero. For the student, zero deliveries changed correctness. Rerunning a whole native batch can change its token sequence. The original short run exactly matched 169/224 truncated Base trajectories and 220/224 student trajectories. The Base rerun versus truncated-long comparison traded three correct answers each way. This distinguishes the effect of the allowance from numerical differences between batched decodes. [Base trajectories](measurements/generalist/allowance-intervention/base.json) · [Student trajectories](measurements/generalist/allowance-intervention/distilled-12031-4096-q8.json)

A review of every long-budget story response found a supported answer in 28/32 cases for each model. The reviewer saw the passages, references and responses in randomized anonymous pairs. The student repaired two mistakes and lost two answers, with a paired 95% interval of −12.5 to +12.5 percentage points. It identified Gwendolen as the speaker and gave the passage's five New York City counties. On another two stories it returned no visible answer while Base identified the burn victim and the fish. Both models answered “Great Plains,” a region explicitly named in the passage. The official CoQA evaluator gave the student 65.52 token F1 versus 23.68 for Base on these 32 first turns. Exact match was 46.88% versus 0%. The official metrics favor concise reference-like answers. This supported-answer count comes from one automated reviewer on development. [Complete judgments](measurements/generalist/content/development/reading-review-4096-q8-long.json) · [Publisher scoring on the subset](measurements/generalist/coqa/development/thinking-long)

## Preference training and longer worked answers

The distilled student generated 512 training-only proposals on 512 distinct source IDs. The verifier accepted 234 correct answers and 192 unambiguous errors, and left 86 unresolved. The next fit combines these with public preference pairs, worked reasoning, and prose rehearsal. The first release consumed 229.86 synchronized optimizer seconds for 512 updates, comprising 256 public, 128 mined and 128 rehearsal examples. In a fresh process its step-384 and step-512 optimizer tensors matched both manifest steps, and its latest weights matched the portable release. [Mining decisions](measurements/generalist/mining/distilled-12031-4096-q8.json) · [Preference release](../adapters/generalist/preference-12031-512.json) · [Verified optimizer recovery](measurements/generalist/verified-resume/preference-12031-512.json)

A separate controlled fit tests whether the model can learn from a complete worked answer. Its corpus contains 4,096 examples from eight families with 1,440,090 target tokens including 864,869 before the closing thought delimiter. Both variants see the full teacher-forced sequence. Only the full variant assigns loss to intermediate reasoning targets. The target-only control spends the same vocabulary-projection cost. Both reuse Base's exact saved probabilities on the same prose rehearsal positions. A clean checkout regenerated ten corpora and cohorts in 87.72 seconds from the pinned local and remote inputs, including both preference splits and the longer reasoning corpus. The overlap audit scans every training request and supervised response for passages copied from held prompts. It found one 68-token historical passage at zero-based row 6,647 of the initial supervised pool, beyond the 3,072-example parent. None appeared in the distilled, public preference or trajectory corpora. This test detects shared passages of at least 39 contiguous tokens and does not establish absence of paraphrase or upstream pretraining exposure. [Clean reconstruction](measurements/generalist/clean-trajectory-inputs.json) · [Exact overlap audit](measurements/generalist/overlap.json) · [Fitting comparison](../research/diagnostics/generalist/trajectory-study.md)

```sh
.venv/bin/python -m scripts.generalist_clean_inputs --extended
.venv/bin/python -m scripts.generalist_overlap
.venv/bin/python -m scripts.generalist_campaign --seed 12031
.venv/bin/python -m scripts.generalist_trajectory_campaign
```

The 512-update preference release delivered 89/224 exact development answers in 142.56 seconds. Its parent delivered 77 in 146.60 seconds. The preference update rescued 28 and spoiled 16, gaining 5.36 points (95% interval −0.45 to 11.16). Its content screen improved in each of the seven families, from 90 to 107 overall, with 28 rescues and 11 spoils (7.59 points, 2.23 to 12.95). Against Base at the original allowance the student gained 31.25 exact points (25.45 to 37.05). It tied on finance, improved on five families and scored 9/32 versus 10/32 on strict instruction following. Eight more instruction responses passed the checker while still capped, an important distinction for deliverable quality. Books and documentation had penalties of 0.029 and 0.047 nats/token versus Base. Closed-book ARC remained lower at 19/50 versus 25/50. On held-out public preference pairs the new fit improved the summed margin over its parent for 157/256 pairs, and length-normalized preference accuracy moved from 166 to 168. The separate 1,024-update distilled model remained faster at 129.67 seconds for 86 exact answers. [Parent comparison](measurements/generalist/comparison/development/thinking/preference-12031-512-q8-vs-distilled-12031-4096-q8.json) · [Base comparison](measurements/generalist/comparison/development/thinking/preference-12031-512-q8.json) · [Retention](measurements/generalist/retention-effects/preference-12031-512-q8-vs-base.json) · [Held preference pairs](measurements/generalist/preference-validation/preference-12031-512.json)

Giving the 512-update preference model 1,024 tokens left all 89 exact decisions unchanged relative to truncating the same trajectories at the original caps. It took 202.33 seconds versus 447.34 for Base and rescued 55 exact deliveries while spoiling 22. The long-allowance exact difference was 14.73 points (8.04 to 21.43). The content screen was 106/224 versus 104/224, a difference of 0.89 points (−5.36 to 7.14). The evidence does not establish a broad advantage in supported answers. Eight-bit stock Base gave the same correct/incorrect decision as BF16 on every ARC item. At this matched precision the student rescued one and spoiled seven, so switching stock Base to int8 cannot account for the six lost answers. Regrading the stored ARC option likelihoods by total log likelihood gave 17/50 versus 22/50. Dividing by option token count gave 23 versus 26. Both alternatives preserve the direction of the deficit. [Long-budget comparisons](measurements/generalist/comparison/development/thinking-long/preference-12031-512-q8.json) · [Token-prefix intervention](measurements/generalist/allowance-intervention/preference-12031-512-q8.json) · [Matched-precision discrimination](measurements/generalist/retention-effects/preference-12031-512-q8-vs-base-q8.json)

The installed command again identified the rescheduled meeting and missing repair date. It answered 7.5 minutes per speaker, using setup plus cleanup as the amount to divide by four. That division was correct given the wrong quantity. The annotated correct answer is 15. The three processes took 1.92, 2.08 and 2.75 seconds. Recomputing the model's own completed equations on the full 64 financial and school-math development requests repaired two answers and spoiled zero. It reached 11/64 under this diagnostic. [Installed prompts and raw replies](measurements/generalist/installed/preference-12031-512-q8.json) · [Executed equations and decisions](measurements/generalist/calculation-audit/preference-12031-512-q8.json)

A separate review considered the visible responses to all 32 instruction-following requests in anonymous pairs against Base. A single automated reviewer preferred the student on five and Base on five, flagged ten pairs with two central failures, found one equivalent response, and left eleven tradeoffs unresolved. A model can win such a pair while missing a requirement. One of the gains supplied three distinct dog names. Both models failed to write a usable hotel advertisement on a prompt which asked them to repeat the request before supplying the ad. At the original allowance the student repeated an eight-token phrase three times in a 64-token visible window on six of the 32 writing requests. Those six consumed another 4,041 tokens after the first detected repetition, and all six hit the limit. This pattern can also occur in legitimate list structure. Among the 3,584 non-prose targets of the separate complete-trajectory corpus, 56 contained such a visible repetition. [All paired writing judgments](measurements/generalist/content/development/writing-review-preference-512.json) · [Generated repetition profiles](measurements/generalist/repetition)

On the long-allowance reading panel the preference model supplied supported answers on 30/32 stories against 28/32 for Base, two rescues and zero spoils. Twenty-three visible answers were byte-identical to an answer to the same question in the earlier blinded review. The same reviewer checked the nine new strings against the passages with the student identity known. The paired 95% interval was 0 to 15.63 percentage points. [All inherited and new decisions](measurements/generalist/content/development/reading-review-preference-512-long.json)

The installed generalist command also accepts `--base`. This loads untouched ordinary-depth Base in BF16 by default. The adapter command retains its four-bit default, so use the explicit eight-bit setting to reproduce the preference operating point. Both commands use the same thinking template and greedy native batch-one policy. A new wheel and isolated environment preserve the original installed comparison.

```sh
outputs/generalist-demo-env-comparison/bin/loopqwen generalist --base --prompt-file request.txt --max-tokens 384
outputs/generalist-demo-env-comparison/bin/loopqwen generalist --weights adapters/generalist/preference-12031-512.safetensors --bits 8 --prompt-file request.txt --max-tokens 384
```

## Continuing preference training to 2,048 updates

With the same split, optimizer and objective, the first seed reached 97/224 exact answers in 131.99 seconds at eight bits. Untouched BF16 Base completed 19/224 in 280.16 seconds. The student rescued 84 and spoiled six. Correct jobs per minute rose from 4.07 to 44.09. The paired exact gain was 34.82 percentage points (95% interval 29.02 to 40.63). This is the first release to clear the registered exact-delivery, service and prose thresholds on this development panel. [Paired decisions and times](measurements/generalist/comparison/development/thinking/preference-12031-2048-q8.json)

| Complete exact deliveries | Base | Distilled parent | Preference 512 | Preference 2,048 |
|---|---:|---:|---:|---:|
| Commonsense | 1 | 14 | 19 | 21 |
| Deduction | 0 | 9 | 10 | 9 |
| Financial reports | 3 | 2 | 3 | 3 |
| School math | 5 | 5 | 6 | 8 |
| Instruction following | 10 | 11 | 9 | 13 |
| Science | 0 | 21 | 24 | 24 |
| Story comprehension | 0 | 15 | 18 | 19 |

Each row has 32 distinct source groups per model. Against its distilled parent the longer fit rescued 33 and spoiled 13 exact deliveries, a gain of 8.93 points (3.13 to 14.73). Its content screen gained 21 against the parent, 33 rescues and 12 spoils. Against Base, content passed on 111 versus 53 items, including 3 versus 4 financial reports. Losing one of 32 exceeds the three-point domain margin. Books and documentation penalties were 0.033 and 0.052 nats per token against Base. On the 50-item ARC construction the model recovered two answers net relative to the 512-update fit and still scored 21 against Base’s 25. [Distilled-parent comparison](measurements/generalist/comparison/development/thinking/preference-12031-2048-q8-vs-distilled-12031-4096-q8.json) · [Prose and discrimination](measurements/generalist/retention-effects/preference-12031-2048-q8-vs-base.json)

The fit used 947.55 synchronized optimizer seconds and 287.28 seconds for frozen-reference evaluation across this preference stage. It consumed 1,024 public pairs, 512 mined exposures and 512 rehearsal examples. The 18.69 MB release loads directly in the installed command. The local optimizer generations at 1,920 and 2,048 passed fresh-process verification. The derived half-strength release described below has a portable delta and can trace its parent to an optimizer generation. [Fit receipt](measurements/generalist/preference-fit/12031-2048.json) · [Restored file hashes and optimizer steps](measurements/generalist/verified-resume/preference-12031-2048.json)

On the unseen room-booking request all four clean installed processes finished. Base subtracted 12 and 18 from 90 and divided the remaining 60 by four, correctly delivering 15. The 512-update model gave 7.5. The 2,048-update model added the two overheads to 90 and gave 30. The half-strength variant gave 16.5. Every arm gave the changed meeting date and correct room on a separate request. The 2,048-update model also identified the missing repair date, then inferred that a repair had never been scheduled. The log supports only the missing date. [All prompts, generation traces and clean process timings](measurements/generalist/installed-comparison)

### Scaling the trained update

At fixed eight-bit serving we halved all LoRA output factors of the 512-update model and its activated gate. Closed-book ARC improved from 19 to 23 out of 50, with five rescues and one spoil. Across all five choice panels the total rose by five. Both prose losses decreased. Exact answers fell from 89 to 84 of 224, and the content screen from 107 to 106. Generation took 128.21 versus 142.56 seconds. This meets the prespecified aggregate diagnostic trade-off. It conceals a redistribution across tasks. School math gained five exact answers and instruction following three, while deduction lost six and science lost five. Eight-bit rounding after fusion enters this intervention. It has no effect on original checkpoint selection. [Registered intervention](../research/diagnostics/generalist/magnitude.md) · [Paired development outputs](measurements/generalist/comparison/development/thinking/half-preference-12031-512-q8-vs-preference-12031-512-q8.json) · [Paired choice and prose results](measurements/generalist/retention-effects/half-preference-12031-512-q8-vs-preference-12031-512-q8.json)

To verify the latest optimizer generations, repeat the installed comparison, and regenerate the paired report from the archived continuations, use the pinned environment.

```sh
.venv/bin/python -m scripts.generalist_recovery preference-12031-2048
.venv/bin/python -m scripts.generalist_installed preference-12031-2048-q8 --comparison-build
.venv/bin/python -m scripts.generalist_compare preference-12031-2048-q8 development
```

The native fit command restores its optimizer and cursor when the requested horizon exceeds the latest saved step. Preparing the frozen-reference targets uses the same parent, miner, fitting seed and requested horizon.

```sh
for operation in reference fit; do
  .venv/bin/python -m scripts.generalist_preference_fit "$operation" --parent distilled-12031-4096 --miner distilled-12031-4096-q8 --seed 12031 --until 2048
done
```

### Matching the independent fit

A pre-fit audit found that changing the preference seed also changed some exposures at the selected horizon. At 2,048 updates the old second-seed schedule would have substituted 79 of 512 mined exposures and 348 of 512 rehearsal exposures. The corrected schedule permutes examples inside 128-update blocks and keeps the exact multiset of tokenized inputs, both preference alternatives, rehearsal indices and repeated examples in each block. All 4,096 positions of the original first-seed schedule, its optimizer and reference routines, and its first 2,048 recorded updates agree with the archived implementation. Only a fresh replica uses the corrected schedule identity. The command below checks these facts against local Git history and fit receipts. [Verification](measurements/generalist/replication-schedule.json)

```sh
.venv/bin/python -m scripts.generalist_replication_audit
```

On all 32 original-allowance writing requests, a model-anonymous ordinal review preferred the 2,048-update student six times and Base seven. Nine pairs had two central failures, nine had unresolved tradeoffs and one was identical. The student produced three distinct dog names and followed the lowercase requirement in an advertisement for witches. On a resignation request it instead asked the employer to keep it in the role. Base conveyed the resignation, though it missed the required opening echo. Neither model produced the hotel advertisement or the Nintendo poem. The registered instruction checker had favored the student 13 to 10. One automated reviewer made the judgments and had seen earlier Base replies. [Every paired judgment, output hash and factual check](measurements/generalist/content/development/writing-review-preference-2048.json)

### Source overlap before independent evaluation

A check of canonical source identities found overlap that the prompt-token search missed. Seven planned confirmation questions had appeared as likelihood choices in the older 250-question panel. Other overlaps include chapters from the same book and separate financial questions about the same issuer and fiscal year. Across the enumerated historical panels and candidate training pools, the supplementary set retains 208/224 development, 927/1,001 confirmation and 320/320 transfer requests. The full registered results and selection rules are preserved. Unknown upstream pretraining, paraphrases and historical records outside the named inputs remain limitations. [Included and excluded IDs, reasons and inputs](measurements/generalist/source-exposure.json)

On those 208 development sources the 2,048-update model delivered 94 exact answers against 18 for Base. With equal weight per family the paired gain was 36.15 points (95% interval 30.13 to 42.14). The content screen counted 105 against 45, a family-weighted gain of 27.33 points (21.40 to 33.10). In finance it counted 3 versus 2 on 24 retained reports, compared with 3 versus 4 on the registered 32. This post-development sensitivity illustrates how two reports can change the domain decision. Independent confirmation still requires the full registered gates. [Per-family comparisons](measurements/generalist/comparison/development/thinking/preference-12031-2048-q8-source-disjoint.json)

### What the native teacher actually supplied

Untouched BF16 Base took 990.15 batch-service seconds to generate on all 512 training-only sources at 1,024 tokens. It finished 377 requests and emitted a visible answer on 391. The frozen whole-answer verifier certified zero outputs. Some finished answers contained an explanation followed by an explicit answer line. A separate post-hoc extraction accepted a final standalone `Answer:` or `Final Answer:` line with an unambiguous value in the expected units or a literal class. Conflicting marked answers stayed unresolved. This recovered 58 correct and 28 wrong delivered values, leaving 426 unverified. The longer Base answer rescued 12 certified short-student errors and spoiled 16 certified correct answers under this diagnostic. Ten of the rescues and 15 spoils came from grounded inference. These checks establish final-value agreement only. The original verifier and training data are preserved. [All marked Base decisions](measurements/generalist/marked-training-answers/thinking-long/base.json) · [Exact paired source IDs](measurements/generalist/marked-training-answers/thinking-long/base-vs-distilled-12031-4096-q8-thinking.json)

### Longer reasoning at 2,048 preference updates

At the common allowance of 1,024 tokens the student delivered 97/224 exact answers in 183.83 seconds against 56/224 in 447.34 seconds for Base. It rescued 64 and spoiled 23. The paired exact gain was 18.30 points (95% interval 11.16 to 25.45). School math was 8 versus 10 and finance was 3 versus 4. The separate content screen was 111 versus 104, with 33 rescues and 26 spoils, or 3.13 points (−3.57 to 9.82). Every one of the student's 224 long trajectories reproduced its original token prefix. Extending the same trajectories past their earlier caps changed zero exact decisions. For Base the same intervention rescued 37 and spoiled zero. The long comparison leaves a broad content advantage unresolved. [Paired scores and service costs](measurements/generalist/comparison/development/thinking-long/preference-12031-2048-q8.json) · [Per-request cutoffs and token matches](measurements/generalist/allowance-intervention/preference-12031-2048-q8.json)

### Keeping the native decode slots occupied

Four queues of 56 keep up to eight native decode slots working on the same ordered 224 requests. Under the original service allowance the student’s occupancy rose from 1.79 to 5.06 returned tokens per generation step. Decode time fell from 105.56 to 54.69 seconds. Total service fell from 131.99 to 82.61 seconds, a 37.4% reduction. The student delivered 95 exact answers against its static 97 (three rescues and five spoils). Its content screen moved from 111 to 110. The paired lower bounds were −3.14 and −3.13 points respectively. Its measured peak MLX allocation was 2.56 GB in both runs. [Student scheduling comparison](measurements/generalist/queued-service/preference-12031-2048-q8.json)

Base’s service fell from 280.16 to 183.05 seconds, a 34.7% reduction. Its occupancy rose from 3.98 to 7.22 and peak allocation rose from 2.60 to 3.06 GB. Base delivered 22 exact answers against its static 19. Its content count stayed at 53, including seven rescues and seven spoils. The content lower bound was −3.13 points. Both deployments exceeded the 20% speed target, and neither established noninferiority at the −3-point quality margin. With both models queued, the student delivered 95/224 versus 22/224 and screened 110 versus 53. Batching can change native greedy trajectories. Exact token sequences survived the change for 171/224 student and 57/224 Base requests. The per-model controls isolate how much gain scheduling alone can buy on an offline workload. [Base scheduling comparison](measurements/generalist/queued-service/base.json) · [Same-queue student versus Base](measurements/generalist/comparison/development/thinking-queued/preference-12031-2048-q8.json) · [All three measured service policies](../paper/generalist/service.pdf)

On all 32 long-budget reading questions the latest student supplied the supported main answer 30 times against 28 for Base. It repaired two and spoiled zero, with a paired interval from 0 to 15.63 points. Twenty-five student strings matched the same question’s previously reviewed answer byte for byte. The reviewer checked the seven new answers with model identity known. One correctly identified the subject of a news story while dropping the passage’s qualifier about responsibility for the injury. On another the student repeated “commonly referred to as Soviet Russia” without naming the republic. [All judgments and lineage](measurements/generalist/content/development/reading-review-preference-2048-long.json)

The 2,048-update portable release consumed 4,018.05 charged native worker seconds (67.0 minutes) across the necessary first-seed fits, soft targets, mining and preference reference. This excludes development comparisons, prior research and CPU data preparation. For the same 224-request workload, the native preparation time equals the accumulated service savings after 28 whole workloads at the original allowance, 16 at 1,024 tokens, or 41 with queued admission. Each comparison prices the student at eight bits and stock Base at BF16. Their answer counts differ, and a new workload can have a different crossover. [Every charged worker and the crossover calculation](measurements/generalist/release-cost/preference-12031-2048-q8.json)

The distilled parent also completed its 512-source, 1,024-token acquisition. It generated 71,452 non-stop tokens in 348.86 batch-service seconds, versus 40,091 in 179.21 seconds at 384. Under the frozen verifier, all 234 earlier correct deliveries stayed correct and all 192 earlier wrong deliveries stayed wrong. One earlier unresolved science response became a verified error. Across both long generators the original acquisition produced zero certified disagreements out of 512 sources and missed the 30-rescue training threshold. The expanded final-line diagnostic found no additional certified student answers. The 12 rescues and 16 spoils from long Base above remain diagnostic. The empty native pair set was excluded from fitting. [Full three-way join and costs](measurements/generalist/native-demonstrations.json) · [Student final-line check](measurements/generalist/marked-training-answers/thinking-long/distilled-12031-4096-q8-vs-distilled-12031-4096-q8-thinking.json)

The held publisher-preference pairs provide another check on what the objective learned. At 2,048 preference updates the student improved the sequence log-probability margin relative to its parent on 156/256 pairs, with median improvement 1.90 nats. Ranking the alternatives by mean token log probability picked the publisher’s preferred answer 163 times, against 166 for the parent and 168 at 512 updates. Using summed log probability gave 146, 148 and 150 respectively. More favorable relative margins can coexist with fewer correct absolute rankings. These measurements use the floating-point training checkpoints. [All 256 held pairs and likelihoods](measurements/generalist/preference-validation/preference-12031-2048.json)

The practical comparison also enrolls the pinned four-bit Qwen3.5-4B instruction model on all 224 development requests. The three local tokenizers reproduced every registered prompt token sequence. Both instruction checkpoints have a different default EOS from Base, so the evaluator explicitly applies 248044 and 248046 to all three. The normal launch below restores and verifies an evicted 4B tensor for the native job and releases a copy it restored itself. [Model, budget and comparison contract](../research/diagnostics/generalist/practical-comparator.md) · [Tokenizer and stop qualification](../research/diagnostics/generalist/practical-tokenizers.json)

```sh
.venv/bin/python -m scripts.generalist_evaluate strong-q4 development
.venv/bin/python -m scripts.generalist_score strong-q4 development
.venv/bin/python -m scripts.generalist_content strong-q4 development
.venv/bin/python -m scripts.generalist_compare preference-12031-2048-q8 development --control strong-q4
```

### Independent fit from Base

Seed 28019 completed the first 768 supervised examples in 269.09 training seconds, versus 280.52 for seed 12031. Both runs took 384 native AdamW steps on the same 33,466 target tokens. Comparing the optimizer receipts with the frozen corpus placed 760 examples at different positions in the two orders. The second fit reached a peak MLX allocation of 5.12 GB and its trained residual gate was 0.000893, versus 0.003888 on the first fit. The 768-example release has SHA-256 `300cf97ff22d15d6d22e2a2e2c66fdc590b0da8db9ed5f5178c0ad58e7a6c8cd`. Selection uses first-seed predictions. The second fit's user-visible accuracy is still unknown. [Paired source audit](measurements/generalist/replication/supervised-768.json) · [Native worker charge](measurements/generalist/charges/ef484ee680164628a2ac583aa907df09.json) · [Fresh-process recovery of generations 672 and 768](measurements/generalist/verified-resume/seed-28019-768.json)

```sh
.venv/bin/python -m scripts.generalist_replication_audit --supervised-examples 768
.venv/bin/python -m scripts.generalist_recovery seed-28019-3072
```

The supervised lineage now retains optimizer generations 2,976 and 3,072. The 672/768 recovery receipt records the earlier verification. Portable deltas at 96, 768 and 3,072 examples still serve inference. The 3,072-example release shares APFS extents with its stored blob and showed zero private data bytes on both paths immediately after verification. The 768-example delta occupies 18,694,144 private bytes after its optimizer horizon aged out.

At eight bits the first-seed 768-example checkpoint delivered 92/224 in 109.79 seconds against its own four-bit release's 86 in 95.50 seconds (16 rescues, 10 spoils). It failed all 32 exact finance requests. The later preference release at the same eight-bit precision delivered 97 in 131.99 seconds, rescuing 26 and spoiling 21 relative to the early model. The difference was 2.23 points (95% interval −3.57 to 8.04). The early supervised model delivered 50.28 correct answers per minute and the preference model delivered 44.09. [Serving precision at the early checkpoint](measurements/generalist/comparison/development/thinking/seed-12031-768-q8-vs-seed-12031-768.json) · [Paired training stages at the same precision](measurements/generalist/comparison/development/thinking/preference-12031-2048-q8-vs-seed-12031-768-q8.json)

### Frozen first-seed selection

All ten registered configurations completed the 224 original requests. The 3,072-example supervised release delivered 84/224 in 108.16 seconds at eight bits, against its four-bit release’s 81/224 in 107.37 seconds. The only release passing the combined exact-answer, service and prose criteria was the 2,048-update preference model at eight bits. Its short and long substantive content results leave independent confirmation closed. The second seed is fitting the frozen recipe. No second-seed prediction entered selection. [All ten configurations and measurement hashes](measurements/generalist/selection/12031.json) · [Paired 3,072-example deployment comparison](measurements/generalist/comparison/development/thinking/seed-12031-3072-q8-vs-seed-12031-3072.json)

The original Base and 768-example int4 retention records lacked a weight identifier. Rerunning the pinned model on every book, documentation and discrimination item reproduced all 390 scored rows in each record exactly, including every sequence log likelihood. The requalification records the old and new file digests and both model identities. The old bytes can also be read from local revision `6c654593`. Fit-only replication resumes the selected second-seed optimizer through `.venv/bin/python -m scripts.generalist_campaign --seed 12031 --replica-fit-only`. This command requires the complete ten-configuration selection. [Two fresh retention runs](measurements/generalist/selection/retention-requalification.json)

### What happens after the calculator answers

On 28 independent financial reports we reran each publisher program and checked the result against both the public execution label and human answer. Four enrolled reports failed that check. The remaining 112 passage, program, correct-return and wrong-return requests took 92.93 seconds on untouched Base. Completed supported deliveries counted 4/28 with the full report, 1/28 with only the cited evidence, 1/28 with the evidence and program, 3/28 with the correct tool return and 0/28 with a deliberately inflated return. The intervention grading accepts rounding to the human target. Providing the correct return rescued two and spoiled zero relative to the program-only request.

Base reproduced the true return’s exact numeric spelling inside its own work 25 times, with 22 of those traces ending without a completed correct answer. It reproduced the inflated value in 22 wrong-return traces. All 28 wrong-return requests exhausted the cap. In the ZBH inventory example, Base both computed 270.1 and recognized that the supplied 316.017 differed, then continued until the cap. A numerical mention in work measures exposure and can include explicit disagreement. [Paired interventions, hashes, costs and source IDs](measurements/generalist/finance-interventions/base.json) · [Raw generated responses](measurements/generalist/generation/finance-interventions/thinking/batch-8/base)

A deterministic reader also consumed the literal public prompt strings. Echoing the supplied return answered 28/28 correct-return prompts and 0/28 inflated-return prompts. Re-executing the reviewer’s program with the project calculator gave 28/28 in each condition and identical arithmetic results for each report pair. The single table-mean operation read its cells from the supplied passage. Parsing and answering all 56 prompts took 1.68 milliseconds in-process on this run. This conditional comparator receives the publisher’s program, operands and public unit indication. Evidence selection and program construction are outside that timing. Its parser was developed against the open development format. [Executable comparison, expressions and outputs](measurements/generalist/finance-interventions/public-calculator.json)

### Both supervised parents fitted through 3,072 examples

Seed 28019 completed 1,536 optimizer steps in 1,078.05 synchronized training seconds, versus 1,098.48 for seed 12031. Both consumed the same 131,371 target tokens. Source order differed at 3,037 of 3,072 positions. The target-weighted online losses were 1.5121 and 1.5108 nats per token respectively. The later independent segment peaked at 5.13 GB of MLX allocation with no swap growth. Fresh-process recovery verified examples 2,976 and 3,072 and AdamW steps 1,488 and 1,536. [Source-by-source audit](measurements/generalist/replication/supervised-3072.json) · [Recovered second-seed release](measurements/generalist/verified-resume/seed-28019-3072.json)

The learned weight changes had similar sizes but different directions. Across the 66 physical projection matrices the cosine between the effective updates of the two seeds was 0.040 at 768 examples and 0.043 at 3,072. Within each seed the early-to-later cosine was 0.736 and 0.734. These computations use the fused low-rank update in float64 before serving quantization and check the rank-space identity against an explicitly formed matrix. Similar online loss can accompany different effective weight changes. [Matrices and comparison by layer](measurements/generalist/update-geometry)

Both independently fitted supervised models now have complete eight-bit development generations. Seed 12031 delivered 84/224 in 108.16 seconds and seed 28019 delivered 89/224 in 111.66 seconds. Base delivered 19/224 in 280.16 seconds. On exact answers the two students agreed in correctness on 193 requests, with 71 both correct and 122 both wrong. The second seed rescued 18 first-seed errors and spoiled 13 correct answers. Its difference was 2.23 points (paired interval −2.68 to 7.14). Both scored 3/32 on school math, but their three correct questions were completely disjoint. Both missed all 32 financial reports. On a minimum-score arithmetic problem the first seed answered 42 and the second correctly answered 9. On a news story the first correctly gave the subject’s name and the second substituted a group of teenagers. [Paired models by independent source](measurements/generalist/comparison/development/thinking/seed-28019-3072-q8-vs-seed-12031-3072-q8.json) · [Second seed against Base](measurements/generalist/comparison/development/thinking/seed-28019-3072-q8.json)

The source-paired average of these two fixed fits exceeded Base by 30.13 points on exact delivery (95% interval 24.78 to 35.49) and 16.96 points on screened content (11.16 to 22.77). Each source was resampled once with both students and the common Base answer kept together. These intervals condition on the two trained seeds. Neither passed the domain floor. On the 208-source disjoint subset the students delivered 79 and 83, against 18 for Base. Both reached 23/50 on closed-book ARC against Base’s 25 and passed both prose-loss margins. These are intermediate supervised weights in the frozen preference replication. [Conditional two-fit estimates](measurements/generalist/replication/thinking/seed-12031-3072-q8-and-seed-28019-3072-q8.json) · [Independent retention](measurements/generalist/retention/seed-28019-3072-q8.json)

### Reserving the last 64 tokens

Forcing a single close-thought token at the fixed deadline raised Base’s content screen from 53/224 to 91/224, with 40 rescues and two spoils (16.96 points, 95% interval 12.50 to 21.43). Completed exact deliveries rose only from 19 to 22 (four rescues, one spoil). Service took 273.43 versus 280.16 seconds. Of 158 actual boundary interventions, 157 had the identical prefix in the ordinary run. Base produced visible text on every request but still reached the cap 153 times. On the 32 changed science and commonsense content flags, all original answers were empty. An unblinded automated review found 17 new fragments endorsed the keyed option, 13 left the choice unresolved, and two endorsed the wrong option. Only one of the 32 finished. [Deployment comparison](measurements/generalist/answer-reservation/base.json) · [All reviewed fragments with judgments](measurements/generalist/answer-reservation/choice-review-base.json)

The same rule changed ten student requests, all with exactly matching prefixes. It rescued zero and spoiled three. Two science answers and one pronoun resolution changed from correct to wrong, including counting a chromium nucleus’s particles as 28 instead of 52. All 214 early-closing outputs stayed token-identical. Exact delivery moved from 97 to 94, content from 111 to 108 and service from 131.99 to 130.94 seconds. Under the common reservation the student exceeded Base in completed delivery by 32.14 points (26.34 to 37.95) and in screened content by 7.59 points (0.89 to 14.29). The content gain missed the ten-point threshold, and the student trailed on commonsense and financial content. Neither model qualified for deployment with this policy. [Student interventions](measurements/generalist/answer-reservation/preference-12031-2048-q8.json) · [Two models under the same reservation](measurements/generalist/comparison/development/thinking-reserve/preference-12031-2048-q8.json)

The preference student took 20.97 seconds for all 112 ordinary financial interventions. On the 28 checked reports it delivered supported numbers seven times with the full report, ten with the cited passage, seven with the passage and program, 18 with the correct return, and five with the inflated return. Adding the correct return to the program rescued 14 and spoiled three. Replacing it with the inflated return rescued one and spoiled 14. The student delivered the inflated number 13 times. Reserving answer tokens preserved its five condition-level success counts. For Base, the same reservation exposed a number on all 28 true-return and all 28 wrong-return requests. It still completed only three correct true-return requests and no wrong-return requests. The final numeric extractor matched the inflated value in seven unfinished visible fragments. [Student outcomes and source-paired transitions](measurements/generalist/finance-interventions/preference-12031-2048-q8.json) · [Base after reserving answer space](measurements/generalist/finance-interventions/thinking-reserve/base.json) · [Figure from raw measurements](../paper/generalist/answer-delivery.pdf)

Reproduce the aggregate and conditional comparisons with `.venv/bin/python -m scripts.generalist_decision_controls`. To regenerate the figure, run `.venv/bin/python -m scripts.generalist_figure delivery paper/generalist/answer-delivery.pdf`. One first analysis process rejected the protocol option after native generation had finished. The corrected command reused those same raw records and completed successfully. [Corrective command receipt](measurements/generalist/campaign/decision-controls-recovery.json)

## How preference training changed the value of the extra visit

At fixed eight-bit distilled weights the second visit to attention layer 19 rescued nine and spoiled one completed answer. At the selected preference weights it rescued two and spoiled four. The sole net change by family after preference training came from school math, where the second visit reduced delivery from ten to eight. The learned residual scale increased slightly, from 0.003008 to 0.003251. Its magnitude alone did not predict whether the visit would help. [Distilled decisions](measurements/generalist/comparison/development/thinking/distilled-12031-4096-q8-vs-distilled-12031-4096-q8-once.json) · [Preference decisions](measurements/generalist/comparison/development/thinking/preference-12031-2048-q8-vs-preference-12031-2048-q8-once.json)

| Trained weights | Physical visits to layer 19 | Exact / 224 | Content / 224 | Batch service seconds |
| --- | ---: | ---: | ---: | ---: |
| Distilled | 1 | 69 | 82 | 145.49 |
| Distilled | 2 | 77 | 90 | 146.60 |
| Preference | 1 | 99 | 114 | 122.35 |
| Preference | 2 | 97 | 111 | 131.99 |

The change in the effect of a second visit after preference training was −4.46 points on exact delivery (paired 95% interval −8.04 to −1.34) and −4.91 points on screened content (−8.48 to −1.34). Each of 10,000 bootstrap draws kept all four outcomes for a source together and resampled within family. This analysis conditions on one training lineage and the open development sources. With preference weights a single visit saved 7.3% of service time, below the 20% systems threshold. The second seed will test whether the training-stage interaction replicates. Regenerate with `.venv/bin/python -m scripts.generalist_visit_interaction`. The installed command accepts `generalist --weights adapters/generalist/preference-12031-2048.safetensors --bits 8 --single-visit`. [Inputs and four-way estimate](measurements/generalist/comparison/development/thinking/visit-training-interaction.json)
