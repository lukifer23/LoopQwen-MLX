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
