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
