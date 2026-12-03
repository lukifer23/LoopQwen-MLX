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

Holding the distilled weights and the 8,960 target tokens fixed, int8 reduced loss by 0.134 on books and 0.110 on documentation compared with int4. Relative to BF16 Base the int8 penalties were 0.027 and 0.036, respectively. This release clears the 0.10 ordinary-prose margin at int8. Its full generalist quality and speed must still be evaluated at that precision. [Per-item losses and closed-book discrimination](measurements/generalist/retention)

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
