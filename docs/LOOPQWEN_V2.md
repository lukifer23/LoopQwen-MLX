# LoopQwen v2 on the M3 Pro

The v2 product comparison uses the trained candidate and the certified 24-layer Qwen3.5-0.8B-Base. K1 and K2 use the same candidate weights for a separate recurrence measurement. The starting checkout is `e1385b781824865b59c2ce075ca8e9bd39f50adb`, tagged `paper-v1.0`. The preregistration preceded the first parameter update in `ae1a528`. [Frozen hypotheses, thresholds and stopping rules](../research/diagnostics/loopqwen-v2/registration.md)

Both fitted checkpoints are archived. The two development misses closed this registration. The commands below replay or restore the finished study. [Decision and open questions](../RESEARCH_GOAL.md#v2-research-handoff)

For local inference, the ready-to-run directories are `exports/standalone-middle-576/base` and `exports/loopqwen-v2/correction-k1` or `correction-k2`. Both depths share the same fitted weights. The parent for a fresh fit is `exports/standalone-middle-576/loop`. Historical tool-release tests have their own on-demand restore commands. [Storage and recovery](STORAGE.md)

## Model and qualification

The first twelve layers are frozen. The candidate keeps update 576’s six trained MLP adapters and input anchor. Its four shared layers run once at K1 and twice at K2. At K2 the suffix receives the first exit plus a rank-32 correction of the second-minus-first state, gated by features of the first exit. The correction starts at zero. Rank-16 adapters on attention output projections in layers 12–15 and MLP gate projections in layers 12–15, 19 and 23 bring the new trainable count to 737,280. The suffix and vocabulary head run at both depths.

Both depths reproduced the one-pass v1 logits exactly on the 26-position real probe. K1 used 24 physical histories and K2 used 28. The largest relative RMS discrepancy across the causal-prefix, chunked-prefill and incremental checks was 1.19%. One disposable optimizer step produced a K2-minus-K1 logit RMS of 0.03135. A cold restart with the saved derivative reproduced all 71 model and optimizer tensors at the following update. Both depth configurations of the installed offline wheel executed `35-18` and answered 17. Qualification weights are restricted to these engineering checks. [Architecture measurements](measurements/loopqwen-v2/architecture.json) · [Restart proof](measurements/loopqwen-v2/restart.json) · [Installed K2 trace](measurements/loopqwen-v2/cli/qualification-k2.json)

## Enrollment

Each of the two sealed cohorts contains 480 independent source groups. The 520 opening variants per cohort include material edits. Each cohort pre-enrolls 120 groups for the longer-output check. The simulation used the 18-group development-independent pilot for source discordance and processing cost. At the design alternative of 48% Base and 65% candidate success, the simulated probability of meeting the primary macro, absolute and relative interval thresholds was 81% at 80 groups per family. The probability including the family point thresholds was 65%. The public panel contains 400 new items from each of five tasks. At zero true public difference and the historical discordance, simulated parity power was 85%. The estimates use 200 simulated studies per size with 10,000 paired bootstrap draws each. They are sensitive to the small pilot and within-source dependence. [Design simulation](measurements/loopqwen-v2/design.json) · [Sealed hashes and source scope](../research/diagnostics/loopqwen-v2/sealed-manifest.json) · [Public benchmark hashes](../research/diagnostics/loopqwen-v2/public-hashes.json) · [Secondary cross-checks](../research/diagnostics/loopqwen-v2/secondary-hashes.json)

The ordinary training rows include human OASST conversations, Dolly responses and reasoning examples. Matched inventory, dispatch and related scenarios vary the material evidence, operation, irrelevant record or availability of an operand. The tool examples start before the opening action and use the local calculator and CSV provider, including error recovery and subsequent turns. The fixed stream contains 235,083 ordinary, 206,057 evidence and 148,933 tool input positions. Every target closes thinking and ends the assistant turn. The fit supervises both exits, contrasts distinguishable outcome tokens and preserves the full Base distribution at up to eight ordinary target positions per row. [Training data, order and hashes](../research/sources/loopqwen-v2/manifest.json) · [Fixed fit settings](../research/sources/loopqwen-v2/fit.json)

## Native setup

From the repository root on an Apple Silicon Mac, use the locked Python 3.12 environment and restore the published pair once. Restoring checks the official shard and the complete inventory of both directories. Use empty destination directories when first restoring v1. [V1 standalone restoration](STANDALONE_MIDDLE.md)

```sh
uv sync --locked --group data --group dev
.venv/bin/hf download Qwen/Qwen3.5-0.8B-Base --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 --local-dir data/standalone-qwen-base
.venv/bin/python -m scripts.middle_depth_portable restore --snapshot data/standalone-qwen-base --arm base --out exports/standalone-middle-576/base
.venv/bin/python -m scripts.middle_depth_portable restore --snapshot data/standalone-qwen-base --arm loop --out exports/standalone-middle-576/loop
.venv/bin/python -m loopqwen resources
```

The native jobs below take the same user-wide lease. Their v2 ledger records elapsed time on every dispatch, including interrupted attempts. The worker stops on elevated pressure, less than 1.5 GiB available memory, swap growth above 1 GiB, peak MLX allocation at 8 GiB or less than 24 GiB disk free. [Native receipts](measurements/loopqwen-v2/charges)

## Reproduce the fixed first screen

Use a separate checkout for a fresh timing or fit. The normal runners resume any trace already present and verify existing archives. In the code below, move the tracked receipts and original transports aside **in the new checkout** so independent measurements get their own ledger, archive and per-item files. Keep the tracked design, rubrics and masked judgments in place. Perform the native setup above inside the new checkout after preparing it.

```sh
git worktree add --detach ../LoopQwen-v2-reproduction HEAD
cd ../LoopQwen-v2-reproduction
mkdir -p outputs/reference
mv research/results/loopqwen-v2 outputs/reference/transports
mv docs/measurements/loopqwen-v2/charges outputs/reference/charges
for split in dev correction; do
  mkdir -p "outputs/reference/$split"
  for arm in base k1 k2 base-observation k2-observation; do
    path="docs/measurements/loopqwen-v2/$split/$arm"
    if test -d "$path"; then mv "$path" "outputs/reference/$split/"; fi
  done
done
```

Timing and hardware counters naturally differ on remeasurement. The installed-wheel replay checks prompt IDs, generated token IDs, executed calls, actual observations, status and delivered text. The committed tokenized training stream is sufficient to fit. The source-recovery and material builder commands independently reconstruct it from the hashed source files. Startup paths are relative to the repository root.

```sh
.venv/bin/python -m scripts.loopqwen_v2_sources
.venv/bin/python -m scripts.loopqwen_v2_data
.venv/bin/python -m scripts.loopqwen_v2_profile
.venv/bin/python -m scripts.loopqwen_v2_profile --restart
.venv/bin/python -m scripts.loopqwen_v2_export qualify
.venv/bin/python -m scripts.loopqwen_v2_export qualify --passes 1 --destination exports/loopqwen-v2/qualification-k1 --tag qualification-k1
.venv/bin/python -m scripts.loopqwen_v2_fit teacher
.venv/bin/python -m scripts.loopqwen_v2_fit fit
.venv/bin/python -m scripts.loopqwen_v2_screen screen
```

Reinvoking the fitter resumes its latest fully written generation with verified parameter and AdamW tensors, fixed row order and next per-update RNG seed. The model and optimizer update use native MLX. Masked language grades apply the frozen per-item rubric. Executed SQL, JSON, real tool observations and paired source intervals are graded by code. Intermediate checkpoints serve restart only. [Development rubrics](../research/diagnostics/loopqwen-v2/dev.json) · [Grader validation](../research/diagnostics/loopqwen-v2/grading-addendum.json)

## Restore update 986 without fitting

The 20,550,408-byte transport contains generations 960 and 986, their exact AdamW states and fitted tensors, the resume pointer, and the ordinary teacher targets. Restore the v1 directories using the commands above first. The restored K2 file inventory matched the original export byte for byte. Both K1 and K2 use the update-986 weights. [Transport manifest](../research/results/loopqwen-v2/screen.json) · [Restore verification](measurements/loopqwen-v2/exports/screen-restore-check.json)

```sh
.venv/bin/python -m scripts.loopqwen_v2_retain restore screen
.venv/bin/python -m scripts.loopqwen_v2_export export --checkpoint checkpoints/loopqwen-v2/screen/8129/step-0986 --destination exports/loopqwen-v2/screen-k2 --passes 2 --tag dev-k2
.venv/bin/python -m scripts.loopqwen_v2_export export --checkpoint checkpoints/loopqwen-v2/screen/8129/step-0986 --destination exports/loopqwen-v2/screen-k1 --passes 1 --tag dev-k1
.venv/bin/python -m loopqwen ask --checkpoint exports/loopqwen-v2/screen-k2 --tool-format qwen --calculator --prompt 'Please actually use the calculator: an amplifier rents for 17 dollars per night for 6 nights. A 45-dollar refundable deposit is separate. What is the rent alone?' --max-tokens 512 --trace
```

## Restore correction update 676 without fitting

After restoring the published parent directories, the correction archive reconstructs the exact resume boundary, previous generation and Base teacher state. The 22,879,082-byte archive rebuilt all 15 K2 export files byte for byte. The packaged runtime is built at `fb6d303f8b31695670d2fd1aa2b3e2d044b36e5b`. The K1 bundle shares the fitted tensor SHA-256 `44475bea485bfc4229676195fb3dc38b7a9f21d3924f243ce7edf76d0bab8823`. [Checkpoint transport](../research/results/loopqwen-v2/correction.json) · [Cold restore inventory](measurements/loopqwen-v2/exports/correction-restore-check.json)

```sh
.venv/bin/python -m scripts.loopqwen_v2_retain restore correction
.venv/bin/python -m scripts.loopqwen_v2_export export --checkpoint checkpoints/loopqwen-v2/correction/8129/step-0676 --destination exports/loopqwen-v2/correction-k2 --passes 2 --tag correction-k2
.venv/bin/python -m scripts.loopqwen_v2_export export --checkpoint checkpoints/loopqwen-v2/correction/8129/step-0676 --destination exports/loopqwen-v2/correction-k1 --passes 1 --tag correction-k1
.venv/bin/python -m scripts.loopqwen_v2_restore_check correction
.venv/bin/python -m scripts.loopqwen_v2_replay correction
.venv/bin/python -m loopqwen ask --checkpoint exports/loopqwen-v2/correction-k2 --tool-format qwen --calculator --prompt 'Use the calculator for the shipping invoice. We sent 7 parcels at 16 dollars each, with one flat 9-dollar discount on the invoice. How much do we owe?' --follow-up 'Use the calculator to split that invoice equally between two branches. What does each branch owe?' --no-reuse-prefix --max-tokens 512 --trace
```

## Reproduce the correction

The second fit restarts from the verified v1 one-pass state. It uses the 12-source training-only roll-in from update 986, including five observed first-action failures. Its 360,511 processed positions comprise 143,787 ordinary, 126,261 evidence and 90,463 tool positions. All 2,704 targets close thinking. Peak learning rate is 0.00012. Each fit has its own restart pointer and retains its two latest complete generations. [Correction registration](../research/diagnostics/loopqwen-v2/correction-fit.md) · [Actual rows, positions and source hashes](../research/sources/loopqwen-v2-correction/manifest.json) · [Real learner histories](measurements/loopqwen-v2/learner-fit-only/receipt.json)

After masking digits, the original and material-edit prompts have identical wording for all 120 paired synthetic sources in the first fit and all 184 in the correction. Every material edit changes the supervised visible answer. Every irrelevant edit preserves it. The correction has a numerical shortcut: 110 of 125 fitted regional material edits have a margin of three. The held-out correction documents use independently specified decisions and amounts. Across 2,000 enrolled public stems, the first fit contains one incidental one-word overlap. The correction contains two short matches, “Seeds” and “Planets orbit,” in identified Dolly, ASDiv and qualitative-relation fit sources. No benchmark answers entered the fits. [Matched wording and margin distributions](measurements/loopqwen-v2/wording-audit.json) · [Correction stem audit](measurements/loopqwen-v2/correction-public-fit-overlap.json)

The tracked compressed rows and order are ready for the teacher and fit commands. To reconstruct them from source, first restore the initial screen K2 export. Rebuild the training-only learner histories and then the data stream.

```sh
.venv/bin/python -m scripts.loopqwen_v2_learner freeze
.venv/bin/python -m scripts.loopqwen_v2_learner run
.venv/bin/python -m scripts.loopqwen_v2_correction_data
.venv/bin/python -m scripts.loopqwen_v2_fit teacher --source research/sources/loopqwen-v2-correction
.venv/bin/python -m scripts.loopqwen_v2_fit fit --source research/sources/loopqwen-v2-correction --branch correction
.venv/bin/python -m scripts.loopqwen_v2_screen correction
.venv/bin/python -m scripts.loopqwen_v2_replay correction
```

Both screens store prompt IDs, raw and delivered generations, all provider requests and actual responses, wall time and MLX peak in compressed JSON. The first screen uses the split name `dev`, the correction uses `correction`. The 512-token allowance applies to each model generation, including a generation after a real callback. Each user exchange permits up to four such generations. Both models finish the full-budget job. The common deadline score counts jobs completed in time, using 12 seconds for ordinary requests and 30 for tool jobs. Late completions and failures are charged the deadline in time-to-correct. The analysis averages variants within sources before computing family means. Language rubrics have a single arm-masked review. SQLite execution on hidden records, structured-output comparison, callback semantics and source bootstrap calculations run locally. A rerun uses the retained reviews for identical outputs. Newly generated answers with different content hashes require a fresh masked review.

```sh
for split in dev correction; do
  .venv/bin/python -m scripts.loopqwen_v2_grade "$split" base k2
  .venv/bin/python -m scripts.loopqwen_v2_grade "$split" k1 k2
  .venv/bin/python -m scripts.loopqwen_v2_decision "$split"
  .venv/bin/python -m scripts.loopqwen_v2_decision "$split" --recurrence
  .venv/bin/python -m scripts.loopqwen_v2_stages "$split" base k2
  .venv/bin/python -m scripts.loopqwen_v2_doc_stages "$split"
done
.venv/bin/python -m scripts.loopqwen_v2_verify
.venv/bin/python -m scripts.loopqwen_v2_account
.venv/bin/python -m scripts.loopqwen_v2_close
```

## Recover the enrolled evaluation material

The original cohort identities and grading manifests are tracked. These commands recover the source bytes, reconstruct the local evaluation payloads, and check their hashes. They perform enrollment only. Public harness dependencies live in their own environment.

```sh
.venv/bin/python -m scripts.loopqwen_v2_sources
uv venv --python .venv/bin/python data/standard-five/env
uv pip install --python data/standard-five/env/bin/python 'lm-eval==0.4.13'
data/standard-five/env/bin/python -m scripts.loopqwen_v2_public
.venv/bin/python -m scripts.loopqwen_v2_seal
.venv/bin/python -m scripts.loopqwen_v2_secondary
.venv/bin/python -m scripts.loopqwen_v2_overlap
.venv/bin/python -m scripts.loopqwen_v2_overlap --correction
.venv/bin/python -m scripts.loopqwen_v2_wording
```

## Rebuild the draft paper

From the repository root, Typst reads the committed paired decisions directly. Changing a gate or rerunning a screen requires reviewing the prose, figures and tables together. Update the results guide at the end of a fit or scoring stage, then reconcile the README and paper before a release. [Draft PDF](../paper/loopqwen-v2/loopqwen-v2.pdf) · [Source](../paper/loopqwen-v2/loopqwen-v2.typ) · [Storage policy and recovery](STORAGE.md)

```sh
uv sync --locked --group paper --group data --group dev
.venv/bin/python -c "import typst; typst.compile('paper/loopqwen-v2/loopqwen-v2.typ', output='paper/loopqwen-v2/loopqwen-v2.pdf', root='.')"
```
