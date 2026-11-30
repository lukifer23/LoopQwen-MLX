# LoopQwen-MLX

Can repeating four pretrained layers help a small language model use the evidence it has read? LoopQwen tests that question on an **18 GiB Apple M3 Pro**, using native MLX, a Qwen3.5-0.8B text decoder, real tool callbacks and complete documents.

## V3 research status

**The v3 mechanism is built and its Metal hot path is qualified. No fit has run, so
there is no accuracy number yet.** A separate 2,804,736-parameter recurrent state module
sits between a frozen Qwen prefill and the frozen vocabulary head: eight 128-wide slots
query a read-only prompt evidence bank, run one learned transition K times, and condition
ordinary generation through a zero-initialised residual bridge. At initialisation it is a
bit-exact bypass of Base.

The M0 gate drives the real fit entry point through one K3 batch on Metal: finite loss
4.7275, 18 of 18 tensors changed by one AdamW update, gradient through the recurrent
transition from the field loss, endpoint delivery through the bridge after it moved,
frozen Base digest unchanged, exact optimizer save and restore, and a 3.63 GB Metal
capture of the real training step. Cached and uncached logits agree exactly.

M1 adds two integer-only task families with two independent exact-arithmetic references,
structural-group splits with zero training/evaluation overlap, and a frozen-Base feature
cache. At pilot scale the measured fit floor is 5,641 positions/s, which puts the
registered 250K milestone at a hot-batch projection of 44.3 s (superseded: real driver measured, see the v3 results page).

**Unmeasured, not negative:** depth extrapolation, causal use of carried state,
carry-only continuation, language delivery and broad product quality. 188.0 charged
worker-seconds of 28,800 were used, all in the profile stage.
[Results and verdicts](docs/LOOPQWEN_V3_RESULTS.md) · [Run guide](docs/LOOPQWEN_V3.md)
· [Registration](research/diagnostics/loopqwen-v3/registration.md)

## V2.1 research status

**The v2.1 mechanism gate and its repair both missed.** On fresh three-transition cases
the repaired checkpoint scored **153/240 at K3 versus 70/240 at K1** (+34.58 points).
At fixed K3 the child gained 4.17 points over its parent on those cases, concentrated
in routing. Both checkpoints solved **0/20 complete one-fact ledger pairs**. The
child scored 105/240 at K6 versus 106/240 at K3 on fresh six-transition problems.
The activation swaps failed their controls, leaving the causal mechanism unresolved.
The original depth panel shares instances with development, and the separately
corrected original natural-answer score has a paired interval that spans zero.
Storage recovery, native decoder execution and the portable verifier passed independently.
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
