# LoopQwen-MLX

Can repeating four pretrained layers help a small language model use the evidence it has read? LoopQwen tests that question on an **18 GiB Apple M3 Pro**, using native MLX, a Qwen3.5-0.8B text decoder, real tool callbacks and complete documents.

## V2.1 research status

**The v2.1 mechanism gate missed, the permitted repair missed, and the carried state
turned out to be context.** The selected checkpoint (step 491, 500,853 processed
positions) solved 145/240 held-out three-transition cases at K3 versus 83/240 at K1,
**+25.83 points** (paired 95% +17.50 to +34.58); K3 reached **60.42%** against the 70%
bar. The repair added text-level intermediate-state supervision and, on fresh items,
raised the same weights **+4.17 points** (+13.75 routing, ledger unchanged) without
repairing the ledger or reaching 50% on unseen six-transition cases. Donor and recipient
states after one pass are only 13.5% apart, so no transplant of the carried state moves
an answer; free-form delivery rose (29→38 correct, 36→61 complete) while the structured
natural probe stayed flat. Two published readings are corrected: free generation rose (+3.42, 95% −1.32
to +8.16) rather than falling, and the development panel was an instance subset of the
held-out gate panel. Memory, curriculum, RSI and product stay closed. Storage/recovery,
the native decoder and the portable verifier passed independently.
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
