# Learning a procedure for later requests

The new P1 lineage starts at `0c7df4e228de9443de40bb5bb71a48113097fb2f`. Fetching the public main ref on the M3 Pro returned that same SHA. All earlier panels are open development evidence. A12 stays paused. Git parent queries are held outside prompt and model selection. [Prospective pilot](../research/diagnostics/procedure/pilot.json)

[Procedure manuscript (PDF)](../paper/procedure/procedure.pdf) · [Typeset source](../paper/procedure/procedure.typ) · [Installed demonstrations](#installed-examples)

## Assets recovered on this Mac

Commands below use `.venv/bin/python -m` from the checkout. Each row identifies the measured comparison and the local restore boundary.

| Observation | Frozen record | Physically available model or state | Entry point | Scope |
|---|---|---|---|---|
| Trained native carry delivered 41/48 on the six-fact panel | [Writer–reader study](measurements/native-handoff/analysis.json) | Certified Base export and `adapters/native-handoff/n1-05000.safetensors` | `scripts.native_handoff example` | Tuned writer and reader against Base and crossed interfaces. Exact code recall. |
| Keyed store 32/32, replay 29/32, tuned GDN 18/32 | [Serving study](measurements/native-cost/analysis.json) | Same n1 release | `scripts.native_cost_report` | Explicit codes. Keyed system has a parser. |
| R1 short K1 43/60, K2 41/60, untouched Base 22/60 | [Original scores](measurements/routing-successor/result.json) | Both [adapter deltas](../adapters/routing-successor/release.json), local R1 generation store | `scripts.routing_successor_export --verify k1` | Full source, three moves, 48 independent graphs. |
| A12 reached the matched release at step 1,750 | [Shutdown](measurements/paired-successor/pause.json) | Both deltas under `adapters/paired-successor`; mixed optimizer 1,800/1,850 and twin 1,700/1,750 in local store | `scripts.paired_successor_eval check mixed` and `check twin` | Both releases rechecked here. Exact resumption needs optimizer generations. Sealed panels unopened. |
| V2.1 K3 solved 145/240 against K1 83/240 | [Same-weight and repair diagnostics](LOOPQWEN_V21_RESULTS.md) | External store pin `pins/mechanism-0.5m`; separate repair pin | `scripts.loopqwen_v21_mechanism eval --pin pins/mechanism-0.5m` | Selection overlap on original cohort; donor attribution unresolved. |
| Integrated V3 best 33/187, Base 31/187; isolated transition repair reached 98.7% at six moves | [Integration](LOOPQWEN_V3_RESULTS.md) and [diagnostic](LOOPQWEN_V3_DIAGNOSTIC.md) | Local V3 fit, slot and milestone directories; frozen feature generation | `scripts.loopqwen_v3_repair --tag d1 --families routing` | Isolated state prediction and delivered answers are distinct endpoints. |
| Additional ordinary training beat adaptive selection 255/256 to 248/256 at hop six | [Time control](measurements/rsi_time1/decision.json) | `checkpoints/rsi_time1` and `checkpoints/rsi1` | `scripts/rsi_archive.py --archive docs/measurements/rsi_time1` as a Python script | Seed 719, 128 maps displayed twice. Seed 859 missed its retention gate. |

## First fit and stage accounting

On the 18 GiB M3 Pro the twin and recurrent schedules trained 1,556,480 block-adapter parameters from identical initialization for 192 updates. The measured sums of synchronized optimizer-step times were 24.89 and 28.37 seconds. Continuing the ordinary twin reached 221 steps in 28.46 seconds. Each worker, including model loading, has its own charge. The local P1 generation store retains two optimizer generations per lineage. Portable releases contain adapter weights. [Fits](measurements/procedure/fit) · [Release files](../adapters/procedure-p1) · [Worker costs](measurements/procedure/charges)

The schedule changes after evidence ingestion. Each virtual visit has its own GDN and KV state. At W1/R2 the second reader visit starts from a copy of the corresponding first writer visit. At W2/R1 the reader uses the first visit's evidence state. The ordinary coda retains the complete writer's output in its caches. Each reader visit advances once per real query token. The four schedules passed cache offset checks, sibling-fork generation checks, and a chunk ending exactly at the amendment boundary. Relative RMS differences across complete query logits for chunked versus tokenwise execution ranged from 0.0100 to 0.0117. [Qualification](measurements/procedure/crossing-qualification.json)

## Routing interventions

Each selector parses the model's actual final line. A missing, duplicate or illegal final station scores as an error. The candidate trace must start at the supplied station, contain exactly one legal label per move plus the start, and end at its stated final answer. The first check looks up one transition in the public graph. The full check looks up every transition. An invalid candidate falls back to the K1 short answer. The archived exact-path count tests equality of the entire reported sequence with the executed path. The oracle union sees both correctness labels and is unavailable in deployment.

| Archived panel | Requests / graphs | K1 short | Base trace endpoint | Exact path | First check | Full check | Oracle ceiling | Short + trace decode seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three moves | 60 / 48 | 43 | 41 | 36 | 51 | 55 | 56 | 23.843 + 33.154 |
| New wording | 30 / 24 | 16 | 15 | 13 | 19 | 19 | 21 | 12.312 + 17.541 |
| Four moves | 30 / 24 | 23 | 19 | 11 | 18 | 24 | 28 | 13.145 + 16.810 |

All archived final lines parsed. On 30 fresh requests from 24 graphs, K1 short scored 22, sampled short retry 15, brief workpad 15, full Base trace 23, K2 short 16, first check 25, full check 26 and direct execution 30. At equal selection count, longest-first scored 22. First check required decoding both answers, so this tests selection after decoding. Seven certified disagreements from a separate 24-graph mining split entered both fits. Three teach keeping the cheap answer. [Exact-ID join](measurements/procedure/archived-selector.json) · [Fresh outcomes](measurements/procedure/routing-dev-summary.json) · [Training-only accepted cases](measurements/procedure/accepted.json)

## Paired dial outcomes

Each of 32 independent pilot lineages has two editions and two questions per edition. Passing a group requires all four free generations to be correct. Every model scored 0/32. The ordinary update-time control had the most correct individual answers. No model earned the next depth dose or the registered material gain. All-zero paired differences give a degenerate empirical bootstrap. With zero discordances in 32 independent groups the exact two-sided 95% upper bound on the population discordance rate is 10.9%, leaving a five-point population difference unresolved.

| Model and schedule | Correct / 128 | Malformed | Seconds for 32 complete groups |
|---|---:|---:|---:|
| Untouched Base | 1 | 72 | 7.26 |
| Previous R1 K1 | 4 | 0 | 6.60 |
| New matched K1 | 11 | 0 | 7.09 |
| Recurrent W1/R1 | 18 | 0 | 6.88 |
| Recurrent W2/R1 | 18 | 0 | 7.28 |
| Recurrent W1/R2 | 18 | 0 | 7.48 |
| Recurrent W2/R2 | 18 | 0 | 7.92 |
| Update-time K1 | 21 | 0 | 7.07 |

The table sums one evidence ingestion per edition and the two subsequent queries, including fork copies. The typed executor answered all 256 questions across the full 64-lineage panel. On line 30, Oak should stay E and Maple should move from D to E. The matched K1 changed Maple from A to C and kept Oak at C. The recurrent W2/R1 model answered A on all four requests. This edit changed a generated decision without solving the procedure. [World-level scores](measurements/procedure/decision-results.json) · [Twin outputs](measurements/procedure/predictions/twin-192/development-single-30.json) · [Recurrent outputs](measurements/procedure/predictions/recurrent-192/development-single-30.json)

## Compact writer

The reader starts from an empty cache. Sixteen learned slot rows of 128 BF16 values condition a 16-position prefix through a global projection. The producer exits before the consumer reads the immutable artifact. A bank is 4,096 raw bytes and 4,285 serialized bytes. The fixed writer and reader-projection weights, generated cache, and BF16 Base are additional. Independent opaque names identify source editions in the runner. Only the tensor and constant format/weight identity are in each artifact.

Answer-only and consequence-supervised fits each saw the same 96 four-answer source groups. Their synchronized fit loops took 33.81 and 34.14 seconds. On 16 fresh material edits they achieved 0/16 complete groups each. Original banks delivered 8/64 and 6/64 correct. Swapping editions delivered 6 and 6. Zeroing the slots made every answer malformed in both arms. The representation affects answer format but donor swaps do not establish reliable transfer of the changed rule. [Loss registration](../research/diagnostics/procedure/bank-pilot.json) · [Fitting records](measurements/procedure/bank-fit) · [Interventions](measurements/procedure/bank-results.json)

## Restore and reproduce

From this checkout run the following commands with the pinned environment on Apple Silicon. P1 fits resume from their local generation manifests. Each separate invocation after update 48 in the first campaign restored the actual adapter and AdamW state.

```sh
.venv/bin/python -m scripts.procedure_routing
.venv/bin/python -m scripts.procedure_attempts cohort
for arm in base k1 k2; do .venv/bin/python -m scripts.procedure_attempts "$arm"; done
.venv/bin/python -m scripts.procedure_data
.venv/bin/python -m scripts.procedure_revision
.venv/bin/python -m scripts.procedure_fit qualify
for arm in twin recurrent; do .venv/bin/python -m scripts.procedure_fit fit --arm "$arm"; done
.venv/bin/python -m scripts.procedure_fit fit --arm twin --until 384
for arm in base r1-k1 twin-192 recurrent-192 time-twin; do .venv/bin/python -m scripts.procedure_fit evaluate --arm "$arm"; done
.venv/bin/python -m scripts.procedure_bank prepare
for arm in answer paired; do
  for job in fit write read; do .venv/bin/python -m scripts.procedure_bank "$job" --arm "$arm"; done
done
.venv/bin/python -m scripts.procedure_report
.venv/bin/python -m scripts.procedure_demo
```

A fresh virtual environment installed the built wheel and ran the executable policy CLI from outside the checkout. Its Ash cap fell from $14,700 to $14,300, changing a $14,500 offer to decline. Birch kept its $14,700 cap and accepted. A question about an unspecified departure returned unsupported. Each answer identifies its immutable source revision and supporting clauses. [Installed transcript](measurements/procedure/installed-demo.json) · [Sample documents](../examples/procedure)

For a researcher-supplied text file, ingest the UTF-8 document, then ask a natural-language question with `--reader bm25-base`. This source-open path stores and charges the source plus an SQLite FTS5 index. The executable reader accepts the explicit policy, dial and editable signal rulebook grammars. For source-closed prediction use `loopqwen procedure write-bank BANK DOCUMENT --weights WEIGHTS --base BASE` and, from a fresh process, `loopqwen procedure read-bank BANK QUESTION --weights WEIGHTS --base BASE`. It returns generated text and costs. No source citation accompanies a closed bank.

## Mixed-stream conversion

The conversion uses the public paper's sigmoid input coefficient initialized at 4.6 and 0.05 exit smoothing. We mix the original middle-block input with the first visit's output. Restricting training to shared rank-16 adapters and a scalar preserves the 0.8B Base weights. With two exits and a fixed final-exit prior the auxiliary and final vocabulary-loss coefficients are 0.025 and 0.975. Forced identity injection reproduced stock logits exactly; initialization changed complete logit RMS by 1.13% and preserved the last argmax on the qualification input. Twin, incumbent and conversion train on the same 480 examples across six families. The recurrent coda for the auxiliary loss has separate training-only state. [Public method, equations 1–2 and appendix F](https://arxiv.org/html/2610.00673v1) · [Registration](../research/diagnostics/procedure/transfer-pilot.json) · [Token distribution](measurements/procedure/mixture.json) · [Numerical qualification](measurements/procedure/conversion-qualification.json)

## Replication, transfer and where the time went

A second independent fit, seed 63119, saw the same training stream. On 32 newly generated material edits both it and its trained K1 twin again delivered zero complete groups. W2/R1 delivered 12/128 individual answers, the twin 14/128 and untouched Base 8/128. The first seed gave 18, 11 and 1. Across the 64 disjoint worlds there were zero rescued groups, zero spoils and 64 joint failures. The empirical paired bootstrap collapses to zero in this setting. The exact two-sided 95% upper bound on the probability of a discordant group is 5.60%, under independent identically distributed sampling. Pooling worlds across two fits describes these fits and does not estimate arbitrary training-seed variation. [Individuals and world contrasts](measurements/procedure/outcomes.json) · [Replication predictions](measurements/procedure/replication)

The learned coefficient writer generates 16 BF16 coefficients on the document, which scale a shared low-rank residual at the final hidden row. It fit 96 source groups in 13.18 seconds. The 32-byte coefficient vector serializes to 216 bytes. It scored 11/64 on its own bank, 11/64 on opposite-edition banks, 11/64 with unrelated banks, 2/64 with permuted coefficients, and 0/64 after zeroing. All conditions missed complete procedure use. A donor-insensitive correct answer cannot demonstrate acquisition. The answer-only and paired full-source controls also fit the same paired corpus and training targets, using 41.31 and 43.30 seconds. [Bank interventions](measurements/procedure/bank-results.json) · [Shared deltas and their manifests](../adapters/procedure-p1)

| Method | Correct / 32 at Q=16 per edition | Service ms per query including setup | Stored bytes, both editions |
|---|---:|---:|---:|
| Cached full Base | 0 | 68.84 | 45,384,344 |
| Supported 4-bit attention KV | 0 | 69.61 | 40,868,740 |
| GDN only | 0 | 117.97 | 39,093,328 |
| Exact token replay | 0 | 86.41 | 532 |
| BM25 with Base | 0 | 109.73 | 66,095 |
| Executable-authored text notes with Base | 0 | 113.28 | 84 |
| Learned slots with frozen Base | 0 | 46.52 | 8,570 |
| Keyed executable | 32 | 0.0192 | 42 |

This repeated-query workload has one source lineage, two immutable editions, and two alternating questions. Shared model weights, cold process launch and the OS are outside these warm service times. The file sizes and measured native tensor allocation have separate columns in the raw table. Q=1, 4, 16 and 64 use prefixes of actual timed queries. The compact reader saves marginal time against full attention while failing the registered success tolerance against the practical system. At the amendment boundary, saved lower-layer state plus a bank used up to 11,350,291 bytes and produced exactly the BF16 values of a rebuild in all 16 worlds. Median edit latency was 10.44 ms against 30.21 ms for rebuild. Applying only the suffix to the compact bank took 8.98 ms and could change every slot value. [Cost frontier and break-even Q](measurements/procedure/frontier.json) · [Per-edition timings](measurements/procedure/serving) · [Revision interventions](measurements/procedure/amendment.json)

One synchronized update compared projection over the full input against projection at target positions only. Both losses were 1.8246057. The relative L2 gradient difference was 0.00640. A warm document-to-answer job took a median 86.65 ms. Evidence writing consumed 53.79 ms in the first run, followed by query prefill at 14.49 ms. Process peak RSS reached 1.94 GB. This small-batch profile provides no material warm gradient-time win for moving the vocabulary projection. [Synchronized boundaries, resource counters and individual timings](measurements/procedure/step-profile.json)

The conversion study fit three shared adapters to the same 480 examples from six families. Prompt/target token totals were 16,330/160 for policies, 6,417/160 for dials, 6,210/640 for new publications, 5,120/2,560 for ordinary prose, 6,770/241 for SQLite and 5,209/345 for GSM8K training. Ordinary training used 59.43 optimizer seconds, fixed half-residual 79.77, and learned mixing with smoothed exit loss 113.04. Each adapter was held fixed across domains. All three and Base scored 48/48 on new explicit facts and 36/48 on policy decisions. All four failed every complete policy group. The three conversions tied the 36/48 initial-value shortcut on SQLite. Base scored 19/48. On eight open GSM8K test items, Base delivered three correct final lines, ordinary and fixed two-visit models one each, and the learned mix zero. On 48 reduced ARC-Challenge, WinoGrande and SciQ selections, Base and mixed and ordinary conversions scored 31 each, fixed half scored 33. These are altered, reduced setups. On real Git parent swaps after model selection, Base, ordinary and learned mix scored 92, 99 and 98 of 128 but missed every complete repository out of 16. [Transfer scores](measurements/procedure/capability.json) · [Git predictions](measurements/procedure/git-holdout) · [Training data counts](measurements/procedure/mixture.json) · [Method adaptations](../research/diagnostics/procedure/panel-design.md)

Run the following additional commands after materializing the registered cohorts and fitting the releases. State paths for the hybrid cache take a `.safetensors` suffix. Reader forks always start from the saved revision.

```sh
.venv/bin/python -m scripts.procedure_replicate cohort
.venv/bin/python -m scripts.procedure_rulebook build
.venv/bin/python -m scripts.procedure_rulebook run
.venv/bin/python -m scripts.procedure_frontier
.venv/bin/python -m scripts.procedure_outcomes
.venv/bin/python -m scripts.procedure_recovery
.venv/bin/loopqwen procedure write-state state.safetensors document.txt --depth 2 --weights adapters/procedure-p1/recurrent-192.safetensors --base exports/standalone-middle-576/base
.venv/bin/loopqwen procedure read-state state.safetensors 'Where does Oak finish?' --depth 1 --weights adapters/procedure-p1/recurrent-192.safetensors --base exports/standalone-middle-576/base
```

## What supervised local rules changed

Each workshop rulebook assigns two freshly named signals independent permutations of A, B and C. The final clause changes one mapping. Both questions arrive after writing, one chosen to change and one chosen to stay. A text interpreter and an indexed transition reference agree on every intermediate step. Both students start at precisely the published R1 K1 delta. They see 1,200 distinct pairs of rendered source editions. One quarter of training requests require the verified sequence of visited stations. The evaluation requests only a final letter. Equal table pairs can occur across the three-state split because only 36 ordered permutation pairs exist. A second transfer family uses a four-symbol alphabet that appears in no training procedure.

| Open development complete /32 | 400 updates | 800 | 1,200 |
|---|---:|---:|---:|
| Ordinary K1 | 1 | 12 | 16 |
| W2/R1 | 1 | 13 | 16 |

The first evaluation cohort contains 16 new one-operation worlds, 16 two-operation worlds and 32 three-operation worlds. K1 solved 15, 1 and 0 complete groups. W2/R1 solved 16, 0 and 1. Their starting checkpoint solved 2, 0 and 2. Untouched Base solved 1, 0 and 1. W2/R1 rescued two and spoiled one versus K1, an overall gain of 1.56 points with paired 95% bootstrap interval −3.13 to +7.81. A program using only the last named operation solved 20/64. Ignoring the amendment delivered 192/256 individual answers and failed all 64 groups. The complete-group requirement distinguishes copying an old procedure from selectively updating it. [Raw rulebook continuations](measurements/procedure/rules-eval) · [Training curve](measurements/procedure/rules-dev) · [Shortcut and edit scores](measurements/procedure/rule-behavior.json)

On the compact paired bank, a query-name-conditioned linear diagnostic got the initial setting right for 29/256 requests and the consequence right for 25/256. A zero-feature control using the same trained readout got 40 and 34. Neither readout demonstrated accessible settings on new sources. This localizes an interface bottleneck while leaving nonlinear encodings possible. On one real material revision, gradients from the vocabulary, changed-pair hinge and unchanged-pair KL had weighted L2 norms 1.824, 1.089 and 0.0252. The change objective supplied substantial gradient to the writer. [Readout predictions and gradient norms](measurements/procedure/bank-diagnosis.json)

The abbreviated GNU Make and Tar passage intervention used six editions from two actual manuals. Supplying operands or a verified answer under the thinking prompt yielded no strict numeric deliveries within the 192-token budget for Base, ordinary or mixed conversion. Using a short completion with a live calculator changed the result. Base delivered 1/6 on its own retrieved evidence and 6/6 with the verified calculator call. Changing that return by one dropped it to 0/6. The ordinary conversion went from 1/6 to 4/6 and then 0/6. The evidence and operation bottlenecks are distinguishable from the ability to deliver a short, already computed result. [Capped reasoning traces](measurements/procedure/manual-intervention) · [Live calls, operands, returns and final responses](measurements/procedure/tool-boundaries)

The 400-update pilot had zero discordant paired groups. Treating that variance estimate as zero would suggest an empty evaluation. Substituting the exact two-sided 95% upper bound on discordance in a normal 80%-power, five-point calculation gives 342 worlds. A later shared-acquisition test enrolled 360 distinct worlds, 120 at each depth. It freezes the prompt, both fits, hardware, endpoint, scorer, resource exclusions and executable comparator before decoding. Its depth-specific intervals are wider than its pooled contrast. [Registration](../research/diagnostics/procedure/shared-confirmation.json) · [Frozen input hash](../research/diagnostics/procedure/rules-confirmation-sha.json)

The smaller public-reading panel takes eight first eligible HotpotQA validation bridge questions. Base delivered 4/8 with BM25 and 4/8 with the annotated supporting passages. Both mixed-stream trained checkpoints delivered 0/8 under both conditions. All three delivered 0/8 after removing the evidence. This is a material counterexample to interpreting the 48-item choice score as general retention. The capped generation protocol, alternative strict grader, and eight items preclude an official benchmark comparison. [Raw answers and retrieved token counts](measurements/procedure/reading) · [Source and license](../research/licenses/HOTPOTQA-NOTICE.txt)

### Installed examples

`examples/procedure/signal-book.txt` is a handwritten four-station rulebook with two named signals. The revision changes one signal. Starting at A, applying bell then whistle changes the final station from A to D. Starting at B with the same operations still ends at B. Both calls return the actual intermediate stations and the stored operative clauses. This fixture was written independently of the training generator. The two-minute demo also exercises ordered Git parents and a purchasing policy, and shows the response to a request outside the supported grammar.

```sh
uv sync --frozen --all-groups
uv build --wheel --out-dir outputs/procedure-wheel
uv venv --python 3.12 outputs/procedure-demo-env
uv export --frozen --no-dev --no-emit-project -o outputs/procedure-wheel/requirements.txt
uv pip sync --python outputs/procedure-demo-env/bin/python outputs/procedure-wheel/requirements.txt
uv pip install --no-deps --python outputs/procedure-demo-env/bin/python outputs/procedure-wheel/loopqwen-0.1.0-py3-none-any.whl
.venv/bin/python -m scripts.procedure_demo --binary outputs/procedure-demo-env/bin/loopqwen
```

The stored-record analysis works without MLX. From a checkout with Python, NumPy and Matplotlib, run `python -m scripts.procedure_routing`, `python -m scripts.procedure_report`, `python -m scripts.procedure_rule_checks`, `python -m scripts.procedure_outcomes`, `python -m scripts.procedure_primary_table` and `python -m scripts.procedure_frontier`. The native fits, timing and generated predictions require the registered Mac and model export. [Demo transcript](measurements/procedure/installed-demo.json) · [Wheel and dependency identity](measurements/procedure/installed-wheel.json)

The installed hybrid CLI wrote 22,692,349 bytes at W1 and 26,474,433 at W2 for the same source. Each producer exited. Eight independent reader processes matched every enrolled generated token across the four schedules and two future questions. All 248,320 next-token logits were exactly equal after serializing and restoring each qualified in-memory cache. Chunked and tokenwise recomputation earlier exhibited finite BF16 numerical differences. The separately installed compact reader rejected a stale digest and delivered identical token IDs after an unrelated file with the evidence basename was replaced. [Installed schedule checks](measurements/procedure/installed-depth.json) · [All-logit restoration](measurements/procedure/restored-logits.json) · [Compact producer and consumer](measurements/procedure/installed-bank.json)

The 4-bit 4B instruction model restored from the project's pinned upstream digest. Under its 48-token native instruction allowance it delivered 14/16 new facts and exhausted the output budget on 16/16 policy questions. Calibrating an explicit output-format instruction on independent policy examples moved it from 0/16 on the plain instruction template to 12/16 on a separate four-world sensitivity panel. The 0.8B instruction model moved from 0/16 to 4/16. Base got 12/16 with either the formatted instruction or plain completion. Ordinary conversion got 12/16 only under plain completion. These are prompt-sensitive, small practical comparisons. [Pinned checkpoint predictions](measurements/procedure/transfer) · [Calibration and common-prompt results](measurements/procedure/prompt-calibration)

The operand-supervised compact follow-up added 48 executable intermediate answers over 24 training pairs, including eight withdrawal pairs and eight pairs with standing exceptions. Both the slot writer and a full-source one-pass twin received those same targets. Their fit loops took 38.17 and 46.30 seconds. On the original 16 open diagnostic worlds, own slots again delivered 6/64 and 0/16 complete groups. Edition swap gave 4/64 and unrelated slots 5/64. This intervention did not fix compact transfer at the enrolled horizon. [Registered loss and case mix](../research/diagnostics/procedure/bank-operands.json) · [Intervention scores](measurements/procedure/bank-results.json)

On 16 nested SQLite sources, each session opens an outer savepoint, updates a quantity, opens an inner fee review, updates a different table and selectively rolls back an inner or outer scope. Each later question joins the two tables. The executable result matched a separately computed arithmetic reference for both editions and both stores in every case. Untouched Base delivered 10/64 individual answers, ordinary and learned-mix conversions five each, and the initial-value shortcut 40. This operation composition was absent from mixed-stream training. The work-order rationale diagnostic scored the cap, action, operative clauses and both amounts in the comparison independently. None of Base, ordinary or mixed conversion delivered a complete job on its first four source groups. [SQL inputs and traces](../research/diagnostics/procedure/nested-sql.json) · [Nested SQL predictions](measurements/procedure/nested-sql) · [Policy component grades](measurements/procedure/policy-jobs)

The ledger retains the failed first compact fit, the first serving serialization failure and an interrupted reading worker. The first two were fixed and rerun. When the working virtual environment became unavailable during reading, recreating it from the frozen lock restored the native evaluator. The existing model-restore command also holds the user-wide worker lease, so the dependent GPU jobs ran after the verified download. These events did not update historical model archives. [Worker receipts](measurements/procedure/charges) · [Restorable model and optimizer inventories](measurements/procedure/recovery.json)

The mining split used 30 K1 short and 30 Base trace generations for disagreement certification. The seven accepted cases are the only historical-routing-style proposals added to the new training stream, all from fresh graphs. The remaining 23 mining cases were excluded from that accepted set. Executing the registered in-process references for this split took 0.000143 seconds across 30 requests. Candidate decoding and alternative attempts have separate per-request times. No sampled stronger teacher generated the rulebook paths or compact-writer labels. [Mining timings and outcomes](measurements/procedure/mining-summary.json) · [Accepted rows](measurements/procedure/accepted.json) · [Dataset sources and terms](../research/licenses/PROCEDURE-SOURCES.md)

Independent training order 71093 yielded 18/64 complete rulebooks for K1 and 16/64 for W2/R1. Both were 16/16 at one move. K1 solved 2/16 two-move groups, and both scored 0/32 on three moves. On a separate four-station alphabet unseen in training, both first-fit students solved all 11 one-move groups and missed all 21 compositions. The time-matched K1 continued from its own complete 1,200-step optimizer state into a separate lineage. It consumed 198.38 seconds across 1,359 updates, versus 198.28 for W2/R1, and solved 15/64 complete groups on the first cohort. The shared benefit survives new tables and an independent fit but provides little help with composing rules. [New alphabet](measurements/procedure/four-state) · [Independent fit](measurements/procedure/rules-eval-71093) · [Time-matched release](../adapters/procedure-p1/rules-time.json)

An independent audit decoded all 480 actual training records. It replayed the SQLite transcripts, read the two-link publication, executed the dial and policy rules, compared the arithmetic targets to the annotated answers, and matched all 80 distinct prose windows to the original offsets and token sequences from 64 books. All 480 targets matched. [Actual corpus rows, source counts, token totals and verification times](measurements/procedure/corpus-audit.json)

The installed model reproduces a success and a failure on opposite sides of the one-step boundary. On evaluation-20-1 it held C fixed and revised A to B. On evaluation-13-2 its first two-operation prediction was B when the original answer was C. The fresh process still got the other three answers right. The full trace includes input documents, emitted tokens, process times and immutable cache digests. Run `.venv/bin/python -m scripts.procedure_rule_demo outputs/procedure-demo-env/bin/loopqwen` to replay them. [Installed model jobs](measurements/procedure/installed-rules.json)

For 16 paired rulebooks, sharing the real-token prefix between editions reduced median four-answer service from 282.89 to 268.13 ms. All 64 continuations matched independent ingestion. Changing the chunk boundary produced a maximum observed whole-vocabulary RMS deviation of 0.0706, and the 5.2% time gain fell below the systems threshold. The reference path is still available. [Per-world timings, complete-logit differences and outputs](measurements/procedure/shared-prefill.json)

The LongMemEval diagnostic selected the first four knowledge-update targets of at most three words and the first four abstention IDs in the authors’ oracle-session release. Every full session history exceeded the 4,096-token input allowance and was truncated from the beginning. Both conversions delivered 3/4 updated answers from these histories and 2/4 using eight BM25 paragraphs. Neither delivered the stipulated unknown on any abstention case. Base delivered zero under either setup. The reader and grader differ from the official evaluator. [Raw outputs and input costs](measurements/procedure/longmem) · [Dataset and protocol identity](../research/diagnostics/procedure/longmem.json)

## Held-out confirmation

The frozen confirmation used 360 independent rulebooks and 8,640 generated responses. Each source has a material amendment, an affected question and an invariant neighboring question. All six model passes saw exactly the same documents and future queries. The first and second fits start from the same R1 checkpoint with independent training orders and independently sampled supervised forks.

| Complete changed-and-stable groups | One move /120 | Two /120 | Three /120 | All /360 |
|---|---:|---:|---:|---:|
| Untouched Base | 0 | 1 | 0 | 1 |
| Starting R1 K1 | 19 | 1 | 2 | 22 |
| Trained K1, first fit | 110 | 4 | 0 | 114 |
| W2/R1, first fit | 113 | 5 | 0 | 118 |
| Trained K1, second fit | 112 | 1 | 1 | 114 |
| W2/R1, second fit | 116 | 3 | 4 | 123 |
| Direct interpreter | 120 | 120 | 120 | 360 |

Across all depths, W2/R1 rescued 15 and spoiled 11 groups in the first fit, then rescued 15 and spoiled six in the second. Resampling worlds with both fits together gave a mean gain of 1.81 percentage points, interval 0.00 to 3.75. Both conditions of the registered architecture threshold were missed. Applying only the last operation scored 132/360, ahead of every trained model on this mixed workload. Both K1 fits scored 30/48 on reduced public retention against Base 31/48. W2/R1 scored 29 and 27. The positive claim is supervised use of a newly supplied single operation under a material edit. The practical release for the supported rule grammar is the interpreter. [Registered endpoints](../research/diagnostics/procedure/shared-confirmation.json) · [Every model continuation](measurements/procedure/shared-confirmation) · [Paired estimates by depth and fit](measurements/procedure/confirmation-results.json) · [Shortcut controls](measurements/procedure/rule-behavior.json)


On the same 64 worlds and the same W2/R1-trained weights, W1/R1 solved 17 complete groups in a mean 255 ms per group. W2/R1 solved 17 in 268 ms, W1/R2 solved 16 in 287 ms and W2/R2 solved 17 in 297 ms. These timings charge both writes and four generated answers. The development-selected 4-bit instruction competitors on a separate eight-world panel solved zero complete groups. Their 4B and 0.8B models delivered 17 and 12 of 32 individual answers, versus ten for Base. [Schedule records](measurements/procedure/schedule-matrices.json) · [Instruction model predictions and calibration](measurements/procedure/rule-competitors)

Replacing verified training paths with final answers on the same sources, sampled forks and 1,200 updates reduced K1 supervision from 3,000 to 2,400 target tokens. This took 168.91 seconds. The answer-only student solved 16/16 one-operation groups and 0/48 compositions on the open cohort. Using a fresh four-station alphabet it solved 9/11 one-operation groups, compared with 11/11 after path supervision. Both failed all 21 longer groups. This one-fit comparison establishes that one-step acquisition can occur with final labels alone. [Matched ablation](measurements/procedure/rules-eval/answers-only.json) · [New alphabet](measurements/procedure/four-state/answers-only.json)


For eight held-out PG-19 books, the reference continuations contain 256 authentic next tokens. Base averaged 2.933 nats/token, ordinary mixed-stream training 2.970, fixed recurrence 2.964 and learned mixing 2.955. Rulebook-specialized K1 and the W2-trained release averaged 3.240 and 3.062. Closed-book retention and prose send only a reader request to the rulebook models, so both use reader depth one. Raw greedy continuations accompany the target likelihoods. [Source windows and protocol](../research/diagnostics/procedure/prose-continuation.json) · [Generated continuations](measurements/procedure/prose)

Concurrent requests to two immutable compact revisions reproduced all four serial full-logit fingerprints and generated token sequences while sharing one serialized Metal lane. One bank restore increased active MLX allocation by 4,096 bytes and took 0.11 ms. Expansion and embedding took 11.96 ms and yielded a 32,768-byte prefix. Prefill took 31.12 ms and the query cache used 22,683,648 bytes. These component times come from one cold-profiled query. [Allocation, RSS and concurrent request records](measurements/procedure/revision-isolation.json)

A diagnostic held the entire model fixed and optimized only the bank using both future gold answers. Across eight worlds, 16 editions and 32 generated answers, the original writer delivered 2/32 with zero complete worlds. After 24 updates per edition the frozen reader delivered 32/32 and 8/8 complete worlds. The same semantic questions in new wording fell to 16/32 and zero complete worlds. Per-edition target-aware fitting totaled 55.81 seconds. This demonstrates that the bank interface can control the decoder. Learning to write transferable state from the evidence remains unresolved. [Raw intervention, losses, generated answers and timings](measurements/procedure/oracle-bank.json)

On sixteen two-operation open worlds, giving K1 the verified intermediate station and asking for the last operation raised delivery from 33/64 to 64/64 individual answers and 1/16 to 16/16 complete groups. A wrong station made it follow the wrong result on all 64 answers. Base delivered 22/64 either way and missed all groups under the correct-station intervention. This isolates successful final lookup once the preceding transition is resolved. [Intervention protocol](../research/diagnostics/procedure/intermediate.md) · [Matched true and false intermediate states](measurements/procedure/intermediate)

## Spending another model call on an intermediate decision

The optional `loopqwen procedure read-state --stepwise-signals` reader parses the starting station and operation names from the public query. For each operation it reads the same immutable document cache at ordinary depth. Its generated station becomes the public input to the next step. A malformed intermediate stops the job. The host has no source table or reference answer. The enrolled native runs counterbalance mode order and charge both editions and all four answers.

| Fresh two- and three-operation worlds | Ordinary short /40 | Generated steps /40 | Mean seconds/group, short → steps |
|---|---:|---:|---:|
| Untouched Base | 0 | 1 | 0.290 → 0.471 |
| First one-pass student | 0 | 32 | 0.266 → 0.485 |
| Second one-pass student | 3 | 33 | 0.265 → 0.480 |

First-fit paired rescues/spoils were 32/0, second-fit 32/2. The gain intervals were 67.5–92.5 and 57.5–90.0 points. On the held-out three-operation depth the same comparison went from zero to 16/20 and zero to 18/20. The direct system exactly executed 240/240 requests on all 60 enrolled worlds. It averaged 0.030 ms per four-answer group with the source open. Both neural conditions retain a full document cache, and the stepwise condition has an extra generation budget for each additional operation. [Frozen design](../research/diagnostics/procedure/self-steps.md) · [All intermediate model outputs](measurements/procedure/self-steps) · [Independent executable paths](measurements/procedure/self-steps-execution.json) · [Paired intervals and costs](measurements/procedure/outcomes.json)

From this checkout, the following commands re-score the frozen output files and run the installed student on a three-operation amendment. The installed producer exits and deletes its source text before the consumer opens the saved version. Each generated intermediate is checked against its recorded native counterpart.

```sh
.venv/bin/python -m scripts.procedure_rule_demo --stepwise outputs/procedure-demo-env/bin/loopqwen
.venv/bin/python -m scripts.procedure_clean_report
```

Native reproduction uses `scripts.procedure_rulebook build` and `run`, `scripts.procedure_rules_replication cohort` and `run`, and `scripts.procedure_confirmation build` and `run`. The final interface test uses `scripts.procedure_self_steps build`, then `reference`, `base`, `k1` and `k1-seed71093`. Each is a module invoked with the environment’s Python. Public release tensors support inference from their verified digests. Exact optimizer continuation additionally requires the local content-addressed generation listed in the recovery manifest. [Installed generated-step demo](measurements/procedure/installed-self-steps.json) · [Release weights and per-release hashes](../adapters/procedure-p1) · [Recovery inventory](measurements/procedure/recovery.json)

The installed three-operation example is a counterexample to perfect assisted composition. It reproduced every enrolled intermediate from saved evidence, but delivered only three of four final answers. One original-edition answer was C where A was required. [Complete installed transcript](measurements/procedure/installed-self-steps.json)

The full repository test run had 346 passes, 11 skips and one historical provenance failure. The phase-7 exact-resume check encountered two implementation hashes that already differed at the starting commit. Its archived weights, optimizer and metadata verified. Running the original test under its matching revision `0fda5c21` passed from the same physical checkpoint. Reproduce that check with `.venv/bin/python -m scripts.procedure_legacy_check`. The current procedure-specific suite passed all five tests after installing the new reader. [Suite result and source hashes](measurements/procedure/repo-validation.json) · [Isolated exact-resume test](measurements/procedure/historical-recovery.json)

The clean checkout at `65a7eae7` regenerated nine numerical reports, the primary table and all four figure PDFs byte-for-byte using the tracked records. It was supplied with no local model files. [Clean checkout verification](measurements/procedure/clean-reproduction.json)

## Execution report

The locally trained one-pass adapter gained 75.83 and 77.50 percentage points in complete one-operation groups versus its own initialization. A learned reader can apply a new table, revise the affected decision and preserve its neighbor. Free short generation rarely composed two tables correctly. Exposing the model’s generated intermediate to its next read raised composed-group success by 80 and 75 points on fresh worlds. A plausible false intermediate reliably produced a false final action. The paper’s assisted result assumes a parsed public sequence of operation names.

Ordinary fits took 174.81 seconds on the first training order, versus 198.28 seconds for an additional writer visit. On the 40 composed follow-up worlds, generating each intermediate cost about 0.22 additional seconds per four-answer group. The entire campaign ledger settled 4,976.66 worker-seconds (1.38 hours) across 136 dispatches, including three stopped attempts. Sampled peak MLX allocation was 3.95 GB. Minimum available system RAM was 5.42 GB. The registered limit was five worker-hours. The ledger excludes activities such as environment setup, the full repository test run and standalone installed demo invocations. Raw per-process times accompany the demo. [Machine and throughput](measurements/procedure/resources.json) · [Worker receipts](measurements/procedure/charges) · [Archive disposition](STORAGE.md#procedure-campaign-cleanup)

The extra writer visit missed the five-point architecture threshold. Compact banks exposed an interface through which a target-aware optimizer could drive every answer on eight diagnostic worlds, but the document-only writer failed. Ship the typed executor for its supported grammar and the optional generated-step reader for researchers. The next distinguishing experiment is to remove the supplied operation sequence: use independently authored work orders, ask the same checkpoint to identify the operations itself, and intervene separately on the proposed operation list and each generated intermediate.
