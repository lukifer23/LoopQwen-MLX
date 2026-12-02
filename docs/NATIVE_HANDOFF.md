# Crossing Qwen's native recurrent-state writer and reader

On 24 fresh six-fact worlds and their single-code edits, the tuned writer and reader together retrieved 41/48 codes. Both hybrids and untouched Base scored 0/48. The result concerns a single n1 adapter and exact code retrieval through its native recurrent state. It is consistent with co-adaptation or a mismatch between the representations produced and consumed by the two checkpoints.

| Writer → reader | Six facts | Twelve facts | Twenty-four facts | Six facts, fresh replication |
|---|---:|---:|---:|---:|
| Base → Base | 0/48 | 0/24 | 0/24 | 0/24 |
| Base → tuned | 0/48 | 0/24 | 0/24 | 0/24 |
| Tuned → Base | 0/48 | 0/24 | 0/24 | 0/24 |
| Tuned → tuned | 41/48 | 12/24 | 6/24 | 22/24 |

The crossed interfaces also carried a weaker discriminative signal. Forced scoring with a Base writer and tuned reader favored the correct code over the edited alternative by 1.44 nats (world-paired 95% interval 0.79–2.22), and by 0.93 (0.45–1.47) on replication. With a tuned writer and Base reader the corresponding means were 1.06 and 1.45. The tuned endpoint gave 26.59 and 25.91. This distinguishes access to edit information when both answers are supplied for scoring from unaided generation of an exact code.

The six-fact advantage over Base was +85.4 percentage points (world-paired bootstrap 95% interval +72.9 to +95.8). The registered six-fact bar passed. Twenty-four facts remained unseen in training and missed the 50% stress target. The replication varies worlds and positions using the same checkpoint.

| Six-fact conflict, KV(A) + GDN(B), both directions | KV answer | GDN answer | Neither | Mean log P(KV code) − log P(GDN code) |
|---|---:|---:|---:|---:|
| Base | 48 | 0 | 0 | +12.86 |
| Tuned | 1 | 22 | 25 | −13.50 |
| Base, fresh replication | 24 | 0 | 0 | +13.49 |
| Tuned, fresh replication | 0 | 10 | 14 | −13.25 |

With both channels restored from the same prefix the tuned model answered 46/48 correctly. Swapping convolution buffers alone preserved that count. Swapping recurrent matrices alone produced the KV code once, donor code 21 times and neither 26 times. The untouched-unit query remained correct 47/48 with and without the conflict. Donor+donor is the opposite member’s own+own record. The forced-score sign change and the many neither answers are both relevant: the intervention redirected channel reliance and often disrupted exact delivery. The full table also reports invalid outputs, length limits, digit matches and complete-pair successes. Zero-event bootstrap intervals at floor measure empirical resampling variation only.

The matrix worker consumed 472.25 seconds for 60 groups (457 groups/charged hour); 224.00 s went to greedy decode and parsing, 134.37 s to forced scoring, 82.15 s to the suffix, 20.97 s to prefill, 0.48 s to snapshots and 0.26 s to restore. The five initial workers took 499.61 seconds together and peaked at 2.863 GiB MLX. [Charge receipts](measurements/native-handoff/charges)

## Archived baselines

All-member correct/total. N is the number of units in the prefix. Historical scoring took the first four consecutive digits anywhere in the eight-token completion, with newline/EOS stops. M3b kept three exemplars even in its “empty” condition. A8 used a filler line after the facts and an empty history for reset. The two protocols have different prompt IDs. The A8 training curve repeatedly read the same 40 development pairs per size.

| Checkpoint and format | N | Full | KV only | GDN only | Empty |
|---|---:|---:|---:|---:|---:|
| Base, exemplars | 3 | 120/120 | 112/120 | 0/120 | 0/120 |
| | 6 | 120/120 | 114/120 | 0/120 | 0/120 |
| | 12 | 120/120 | 116/120 | 0/120 | 0/120 |
| | 24 | 119/120 | 119/120 | 0/120 | 0/120 |
| Base, no exemplars | 3 | 80/80 | 63/80 | 0/80 | 0/80 |
| | 6 | 80/80 | 62/80 | 0/80 | 0/80 |
| | 12 | 80/80 | 44/80 | 0/80 | 0/80 |
| | 24 | 80/80 | 19/80 | 0/80 | 0/80 |
| n1 step 5,000, no exemplars | 3 | 80/80 | 23/80 | 80/80 | 0/80 |
| | 6 | 76/80 | 12/80 | 73/80 | 0/80 |
| | 12 | 62/80 | 13/80 | 41/80 | 0/80 |
| | 24 | 45/80 | 4/80 | 6/80 | 0/80 |

Exemplar files retain parsed predictions, without the original raw decoded text. For no-exemplar Base, main and shuffle, only aggregate rates survived. Numerators are recovered from those rates against the actual 80-member denominator. At N=24 in M3b the published 100% full figure conditions on the 59 pairs where full succeeded on both members. Across the training evaluations, own-GDN and complete donor-GDN follow have identical deterministic inputs in reversed pair order. The n1 main summary's `steps_done=2000` describes its final invocation from step 3,000 to 5,000. [Machine-readable table with source hashes and shuffle counts](measurements/native-handoff/historical.csv)

## Qualification and work avoided

The original archive reports exact zero-adapter parity and a 0.203125 training/evaluation maximum logit difference. On the original seed-1 probe the latter reproduced with either a full vocabulary projection or a last-position-only projection. The training path uses MLX's differentiable gated-delta update; evaluation uses stock MLX-LM. The difference persists when the projection is held fixed. Exact-length training explicitly rejects masks and per-row lengths.

Across four development comparisons (69 and 300 tokens, zero and nonzero LoRA), restoring the live snapshot gave exact logits. Compared with uninterrupted prefill, split prefill differed by up to 0.21875 in logit space. Training versus stock differed by up to 0.28125. All four next-token argmaxes agreed within each test. Carry answer mean NLL changed by up to 0.0663. The answer loss had a finite prefix-embedding gradient through GDN alone (L2 6.882). Offsets, KV, convolution and recurrent-state differences are recorded per comparison. RoPE uses the physical prefix length for retained KV and zero for a GDN-only handoff. A last-position-only head changed logits by 0.03125 even where greedy IDs agreed, so the study retained the original projection. [Numerical and timing receipt](measurements/native-handoff/qualification.json)

On two fixed development pairs, four actual generations plus reversed aliases reproduced all eight scored outputs. Warm median wall time across three paired repetitions was 0.824 s with reuse and 1.367 s with independent calls. These timings cover ingestion, snapshot, restore and decoding on that panel. The historical routine requested 4,480 generations across four sizes, 40 pairs, two members and 14 conditions. The historical full diagnostics remain available. [Predictions and timing repetitions](measurements/native-handoff/aliases.json)

## Restore and reproduce

The local release commit includes only the selected 37,384,430-byte adapter. The certified Base revision is `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. The portable restore reconstructs the ordinary text export from that original snapshot. Run from a clean checkout containing the release commit on Apple Silicon.

```sh
uv sync --frozen --group figures --group paper
snapshot=$(.venv/bin/python -c 'from loopqwen.model_loader import local_snapshot; print(local_snapshot())')
.venv/bin/python -m scripts.middle_depth_portable restore --arm base --snapshot "$snapshot" --out exports/standalone-middle-576/base
.venv/bin/python -m scripts.native_handoff example
.venv/bin/python -m scripts.native_handoff_report
```

The example asks for Unit 64 after dropping prefix KV. The published development history and its counterfactual edit return 3418 and 6397. The worker verifies the Base inventory, adapter SHA-256 and adapter key/shape/dtype schema. The report rebuilds from archived shards without inference. The diagnostic command below resumes missing group IDs and uses the common lease and resource checks.

```sh
.venv/bin/python -m scripts.native_healthy scripts.native_handoff matrix
```

[Pre-registration](../research/diagnostics/native-handoff/amendment.md) · [Ordered prompts and token IDs](../research/diagnostics/native-handoff/pairs.jsonl) · [Item-level data](measurements/native-handoff/groups) · [Grouped analysis](measurements/native-handoff/analysis.json)


## Paired fitting and policy prerequisites

The initial 12-update test used exactly the same initialized rank-16 tensors and the same ordered episodes in both training arms. A continuous mixed run and two six-update mixed invocations matched the four initial losses; their adapter and optimizer tensors differed by the end of step six, before interruption. At step twelve the development decodes differed. This is a reproducibility failure on real MLX updates and leaves the matched-control acquisition result unresolved. [Probe receipts](measurements/native-pair-probe) · [Investigation protocol](../research/diagnostics/native-handoff/replay-investigation.md)

Full-history Base scored 0/64 strict HOLD/RELEASE answers on the one-entity policy development task. All answers ended with a period. Ignoring just that period post hoc recovered 28/64 answers and 4/32 complete counterfactual pairs, below the 60% pair requirement. A simple color-overlap rule got 48/64 and 16/32 pairs. Full-history comprehension failed before a learned policy handoff could be interpreted. The sealed confirmation panel was left unread by the model. [Raw outputs and input ablations](measurements/native-policy/development.json) · [Scorer sensitivity](measurements/native-policy/diagnosis.json)

## Historical diagnostic timing

The historical fourteen-condition diagnostic was also timed end to end on a fixed counterfactual pair, including every layer group and shuffled-displacement noise. Reusing identical conditions reduced 28 generations to 21. Token IDs and predictions agreed in every condition. Warm time fell from 4.220 to 3.200 seconds. [Full diagnostic timing and outputs](measurements/native-handoff/historical-diagnostic-cost.json)

## What the saved history buys

Each model answered the same two queries on each of 16 histories. Prefix length varied independently of the number of live codes. The eight cells contain one structural world each and a counterfactual edit. The table counts the 32 distinct requests once. Seconds per query are the median across cells after charging half the common prefix ingestion and save time to each request. Each query includes loading its saved history. Repeated warm requests measure time on the same cases.

| Saved history | Correct / 32, Base | Correct / 32, tuned | Tuned seconds per query | Serialized history bytes |
|---|---:|---:|---:|---:|
| Full hybrid | 32 | 29 | 0.475 | 25.8–69.9 million |
| GDN only | 0 | 18 | 0.466 | 19.54 million |
| KV only | 5 | 15 | 0.469 | 6.3–50.3 million |
| KV tail within GDN byte budget | 4 | 7 | 0.464 | 6.3–19.54 million |
| 4-bit KV and GDN | 32 | 28 | 0.483 | 21.3–33.7 million |
| Empty | 0 | 0 | 0.136 | 0 |
| Input IDs, exact replay per request | 32 | 29 | 0.803 | 2,048–16,384 |
| Parsed Unit-to-code store | 32 | 32 | 0.00055 | 52–205 |

The fixed recurrent matrices and convolution buffers total 19,537,920 payload bytes. Full-precision KV adds 12,288 bytes per prefix token. The two component payloads are equal at 1,590 tokens. Full hybrid retains both components. Tail retention keeps the newest complete KV positions and preserves the absolute query offset. The 4-bit arm includes scales and biases. The tuned model also requires 37,355,520 adapter tensor bytes per loaded model.

At 4,096 tokens and three live facts, tuned GDN retrieved 4/4 versus 0/4 under equal-byte KV. Exact replay retrieved 4/4 at 2.025 seconds per query versus 1.055 with GDN. At the same distance with twelve live facts, tuned GDN fell to 0/4 while full, replay, quantized hybrid and keyed lookup each gave 4/4. Across the grid replay preserved full-cache outputs and used far fewer retained bytes. The task-specific store recovered every code with the least nonempty storage and latency. It used the input text to extract records and incurred extraction and lookup time. Its grammar is specific to the explicit Unit records. These small cells support descriptive comparisons. Two warm rounds cannot support a stable p95 estimate.

[Frontier figure](../paper/loopqwen-v3/fig-serving.png) · [Cell estimates](measurements/native-cost/analysis.json) · [Per-history inventory, timings and raw outputs](measurements/native-cost) · [Transient and process allocation by policy](measurements/native-cost/allocation.json)

## Fitting, retention and depth decisions

From identical saved step-six tensors, two independent evaluations of update seven produced equal losses and different gradient and optimizer hashes. Isolated native gated-delta backward runs differed by up to 5.96e−7 on identical inputs. The version-pinned Metal kernel accumulates gradients with floating-point atomics. Using fixed-order MLX-LM gated-delta operations and reference attention backward reproduced a real second update after a fresh-process restore, including its gradient, adapter, optimizer, rolling losses, next episode IDs and greedy outputs. This demonstrates replay at the tested short horizon. [Whole-update comparison](measurements/native-pair-probe/decision.json) · [Primitive measurements](measurements/native-pair-probe/investigation/primitives.json) · [MLX 0.32.4 backward implementation](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/gated_delta_update_vjp.h)

Twelve real updates per arm priced the registered 5,000-update curriculum. The replayable path projects to 20,302 seconds for mixed carry and 19,700 for the full-cache twin, or 11.11 hours for updates alone against a six-hour all-in ceiling. The faster path projects to 2.58 hours but failed exact replay. The pilot and three-seed extension were deferred. No candidate-minus-twin estimate, full-cache non-inferiority, ordinary capability retention or seed-general mechanism claim follows. The frozen likelihood enrollment contains 1,280 items against a prospective requirement of about 982 at historical discordance 0.1125. Another 128 SciQ items use a separate free-answer scorer. [Registration and power](../research/diagnostics/native-handoff/retention-design.json)

The full-history work-order gate missed even after the development-only punctuation sensitivity. Half-input controls each scored 0/64 under the frozen grammar. The existing native routing handoff had only 3/200 pairs on which full history answered both members correctly. Neither task supplied a verified native computed-state input for comparing K2 against K1. Natural shift-note transfer, the equal-time depth comparison and the conditional residual experiment remain untested. No replication budget was opened.

## Worker cost and retained files

The 22 new scientific worker invocations consumed 1,075.29 seconds (0.299 h), including controls and diagnostics. Writer–reader and release checks took 524.64 s, paired-path probes 181.03 s, serving measurements 359.29 s, and work-order comprehension 10.33 s. Peak MLX allocation recorded in the receipts was 3.16 GiB, with zero swap growth at final samples. An additional 22 inherited n2 fitting attempts consumed between 258.74 and 600.33 seconds. The last attempt lost its exit receipt before a machine reboot. Its last heartbeat and verified reboot bound the charge. The inherited 600-item Base choice result has no timing field.

All eight retained optimizer generations across the four development lineages passed content verification. Their local store occupies 897,519,616 APFS-private bytes at audit. The n1 main and shuffle checkpoints and the protected store remain in place. The release contains the exact original adapter. Serving files created for timing were disposable and their byte inventories and outputs are archived. [Charge and generation audit](measurements/native-handoff/iteration.json) · [Adapter identity and private allocation](measurements/native-handoff/restore.json)

The registered jobs have reached their stopping decisions. The numerical reports and new figures can be rebuilt from the item records with the following commands.

```sh
.venv/bin/python -m scripts.native_handoff_report
.venv/bin/python -m scripts.native_cost_report
.venv/bin/python -m scripts.native_pair_decision
```
