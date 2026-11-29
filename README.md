# LoopQwen-MLX

Can repeating four pretrained layers help a small language model use the evidence it has read? LoopQwen tests that question on an **18 GiB Apple M3 Pro**, using native MLX, a Qwen3.5-0.8B text decoder, real tool callbacks and complete documents.

[Read the final paper (PDF)](paper/grounded-answers/grounded-answers.pdf) · [Version 1.0 release](https://github.com/lukifer23/LoopQwen-MLX/releases/tag/paper-v1.0) · [Run the standalone models](docs/STANDALONE_MIDDLE.md) · [Inspect the results and decision](RESEARCH_GOAL.md)

## LoopQwen v2

**The v2 study closed at the registered two-miss stop.** The first fit gained 6.25 points on 24 development sources. On 28 disjoint sources the targeted correction scored 25.00% versus 34.72% for untouched Base. The second pass lost one strict edited-document answer on each checkpoint and fixed none. Broad parity, 15% relative improvement and replication remain unresolved. Both fitted checkpoints have verified standalone restores. [V2 draft paper](paper/loopqwen-v2/loopqwen-v2.pdf) · [Progress and paired results](docs/LOOPQWEN_V2_RESULTS.md) · [Run or restore v2](docs/LOOPQWEN_V2.md) · [Disk footprint, checkpoint rotation and historical restores](docs/STORAGE.md)

## What the v1 experiment found

The selected research checkpoint executes layers 12–15 twice, for 28 layer visits per token. Untouched Qwen Base uses 24. The loop retrieved a changed age that one pass misreported, but still omitted the requested subtraction. Its four-family development gain was **+2.08 percentage points** (paired 95% interval **−9.72 to +15.97**). The interval crosses the two-point deployment margin.

| Evaluation | Untouched Base | Trained loop, two passes |
|---|---:|---:|
| Supported short answers, 512 generated tokens per turn | 2/27 | 5/27 |
| Supported book answers, two novels × two editions | 1/4 | 0/4 |
| Five standard multiple-choice benchmarks, 50 items each | 148/250 | 150/250 |
| Completed local jobs requiring executable tools and follow-ups | 0/2 | 0/2 |

The output allowance mattered. At **128 generated tokens per turn**, the loop met the minimum development gate at **+13.89 points** (paired 95% interval **+2.78 to +22.22**). At 512, Base gained two chat answers and one book answer. Both models scored zero on the verified tool openings at both allowances. [128-token decision](docs/measurements/middle-depth/direct/parent-128.json) · [512-token decision](docs/measurements/middle-depth/direct/parent-512.json)

The custom score gives reasoning, tools, chat and documents equal weight. The standard benchmarks use candidate likelihoods and have a separate paired interval of −2.8 to +4.4 points. Holding the trained weights fixed, one, two and three passes solved **10, 5 and 3** of the 27 short requests. The measured advantage over Base depends on the task and does not establish a general benefit from extra depth. [Per-source outcomes](paper/grounded-answers/grounded-answers-sources.csv) · [Benchmark breakdown](docs/measurements/middle-depth/standard-five/result.json) · [Depth intervention](docs/measurements/middle-depth/direct/short-depth-probe.json)

## Run or reproduce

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
