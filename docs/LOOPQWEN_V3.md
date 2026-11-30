# LoopQwen v3

**Status: fit run; mechanism closed as a negative result (original module and pivot P1). Locked panels not scored.**
This note is the run guide. The measured numbers live in
[the results page](LOOPQWEN_V3_RESULTS.md); the frozen thresholds live in
[the registration](../research/diagnostics/loopqwen-v3/registration.md).

- Base remains `Qwen/Qwen3.5-0.8B-Base`, revision
  `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, certified BF16, frozen.
- v1/v2/v2.1 records, tags `paper-v1.0` and `phase3-dev-250k`, and the corrected
  v2.1 paper are untouched. v3 has its own lineage namespace and its own store path.
- Machine state file: [state.json](../research/diagnostics/loopqwen-v3/state.json)

## What v3 is

A separate recurrent state module between a frozen Qwen prefill and the frozen
vocabulary head. The decoder is never trained and never modified.

```
prompt ──► frozen Qwen prefill ──► read-only evidence bank
                                          │
                    8 × 128 slots ──► learned gated transition × K
                                          │
answer tokens ◄── frozen head ◄── zero-init residual bridge ◄── final slots
```

2,804,736 trainable parameters, ceiling 3,000,000. Module-off is an exact
short-circuit to untouched Base. Full mechanism detail and the frozen thresholds:
[the registration](../research/diagnostics/loopqwen-v3/registration.md).

## Code

| Path | Contents |
|---|---|
| `loopqwen/v3/module.py` | `RecurrentState`: slots, transition, typed readout, residual bridge, counters, intervention hook |
| `loopqwen/v3/worlds.py` | two task families and **two independent exact-arithmetic references** |
| `loopqwen/v3/render.py` | plain-English work order, compact and held-out chatty renderings |
| `loopqwen/v3/corpus.py` | structural-group splits, template holdout, original/edited pairs |
| `loopqwen/v3/features.py` | frozen Base prefill and the memory-mapped evidence/target cache |
| `loopqwen/v3/fit.py` | loss, optimizer, curriculum, checkpointing, gradient probes |
| `loopqwen/v3/generate.py` | greedy decoding through the frozen head, cache parity helpers |
| `scripts/loopqwen_v3_qualify.py` | M0 gate |
| `scripts/loopqwen_v3_build.py` | M1 corpus, feature cache and throughput profile |
| `tests/test_loopqwen_v3.py` | 16 tests: reference agreement, order dependence, legality, split isolation |

## Run it

Everything runs through the repository virtual environment with the user-wide GPU
lease, pressure, swap and disk guards already in place. Run scripts as modules so
the `scripts` package resolves:

```sh
# M0 — qualify the Metal hot path. Writes docs/measurements/loopqwen-v3/qualify/result.json
MTL_CAPTURE_ENABLED=1 .venv/bin/python -m scripts.loopqwen_v3_qualify

# M1 — build the corpus, the feature cache and the throughput profile
.venv/bin/python -m scripts.loopqwen_v3_build --per-family 2000 --dev-per-family 240 \
  --locked-per-family 300

# the deterministic layer only, no GPU
.venv/bin/python -m pytest tests/test_loopqwen_v3.py -q
```

The Metal capture lands in `checkpoints/loopqwen-v3/qualify/metal-capture.gputrace`
(git-ignored, ~3.6 GB). Delete it once the receipt is accepted.

## Environment

`.venv/bin/python` is CPython 3.12.12 on arm64 with MLX 0.32.4, which exposes
`mx.metal.start_capture` / `stop_capture`. The certified release is
`exports/standalone-middle-576/base`; loader, guard and charge ledger are the
existing `loopqwen.ordinary_model`, `loopqwen.hardware.require_metal` and
`loopqwen.worker`.

Every ML worker calls `mx.set_default_device(mx.gpu)`, asserts the default device is
`mx.gpu`, and calls `require_metal()`. CPU is used only for file I/O, tokenisation,
the deterministic verifier, metrics and orchestration. A CPU substitute produces no
v3 result.

## Storage

### Reclassification capability (unchanged, unused on the real store)

`loopqwen/store.py`

- `legacy_orphans(...)` is the single definition of a reclaimable-but-protected
  generation tensor: kind `generation`, protected, unreachable from every ref and
  `previous_manifest` edge, unleased, listed by no surviving manifest, owned by a
  lineage that still retains the keep floor. `retention_plan` and the apply
  operation share it, so a dry run and an apply cannot disagree.
- `retention_reclassify(expected, reason)` recomputes that set under the writer and
  maintenance locks, refuses the whole operation if the count or byte total drifted
  from the dry-run plan, verifies the retained generations of every affected lineage
  **by content**, and only then clears the protection flag.

`tests/test_store_retention.py` covers plan re-entry, refusals and apply. Full store
suites: 24 passed.

**Nothing was deleted, quarantined or reclassified.** The apply path has never run
against the real store.

### The one failing ref

`lineages/qualification/faults-1795985797245/latest` fails content verification: its
`state.json` blob is 7 bytes. It is a fault-qualification remnant where a generation
is deliberately corrupted to exercise fallback. It is **kept as-is**; the damage is
the evidence. No v3 code path touches it.

## Deliberately not done

- No fit, development curve, locked evaluation, RSI, product screen or export.
- No `store-v3` root created. v3 checkpoints currently live under
  `checkpoints/loopqwen-v3/`, which is git-ignored.
- No reclassification, deletion, quarantine, v2 archive restore or v1 bundle smoke.
- No full-scale corpus: the builder ran at 120 lineages per family, not 2,000.

## Code added by the fit

| Path | Contents |
|---|---|
| `loopqwen/v3/grade.py` | exact scorer and the semantic natural-answer grader |
| `loopqwen/v3/evaluate.py` | greedy generation through the head, carry state serialisation, interventions, paired bootstrap, ordinary panel |
| `loopqwen/v3/module.py` | `RecurrentState` (original) and `SlotState` (pivot P1) |
| `scripts/loopqwen_v3_build.py` | corpus plus staged, validated feature cache |
| `scripts/loopqwen_v3_fit.py` | `validate` and `run --to N` (resumable), `--variant base|slot` |
| `scripts/loopqwen_v3_eval.py` | resumable panel evaluation (`smoke`, `dev`, `locked`) |
| `scripts/loopqwen_v3_analysis.py` | frozen lineage and group-aware analysis and gates |
| `scripts/loopqwen_v3_overfit.py`, `loopqwen_v3_basedev.py` | plumbing check and the untouched-Base dev reference |

```sh
.venv/bin/python -m scripts.loopqwen_v3_build
.venv/bin/python -m scripts.loopqwen_v3_fit --variant slot validate
.venv/bin/python -m scripts.loopqwen_v3_fit --variant slot run --to 5000000   # resumes
.venv/bin/python -m scripts.loopqwen_v3_eval --panel dev --checkpoint <pin> --tag <tag>
.venv/bin/python -m scripts.loopqwen_v3_analysis --tag <tag>
```

Feature reads use `pread` under `F_NOCACHE`; a memory-mapped 4.2 GB payload pushed the Mac
to pressure level 2 and the existing guard stopped the run.

## Next (proposed, not funded)

1. **Probe** (about 5 minutes of GPU): decode start node and starting stock/price from
   frozen final-layer versus middle-layer states with the same small readout. Tests the one
   remaining hypothesis, that final-layer states discard token identity.
2. **Only if the middle layer decodes clearly better:** register pivot P2 (swap the evidence
   bank to a middle layer, keep `SlotState`, corpus and gates), with a prediction and the
   fresh seed-3102 confirmation corpus, and obtain owner approval because the registered
   one-pivot limit is spent.
3. **Otherwise:** close the line as a negative result. RSI and product stay locked.
