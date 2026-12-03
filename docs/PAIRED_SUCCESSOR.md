# Paired native recall and full-document routing

The December successor began at `7f7abd39` on an 18 GiB M3 Pro. A12 asks whether the carry objective changes recall relative to a fully trained ordinary-depth adapter. R1 asks whether an additional middle-block visit helps the model route a part through a fully visible document. Each experiment retains untouched Base as an external comparator and includes its own trained twin. [Prospective registration](../research/diagnostics/paired-successor/registration.md)

## Owner-requested pause

The owner paused A12 before its 5,000-update acquisition decision. Dispatch stopped first. The mixed worker exited after a verified checkpoint, all worker receipts closed, and an independent check reacquired the exclusive lease. No fit or evaluation is scheduled. The confirmation and retention panels have zero scored rows. The registered primary threshold and the three-point ordinary retention margin therefore remain unresolved.

| Arm | Last two complete optimizer generations on the Mac | Verified training episodes at latest step | Published adapter at common step 1,750 (SHA-256) |
|---|---|---:|---|
| Mixed carry | 1,800 and 1,850 | 7,400 | `bbdc26cc8b404cc22276ef6c96a05e3d17fe24541e99322e24d1e35245c17443` |
| Full-cache twin | 1,700 and 1,750 | 7,000 | `5b4f46e579d5f7b257a9144fd494f9271acf3e56f2ff26ebee69c431166a1845` |

Each release has 264 tensors and 9,338,880 parameters. File digests and the original in-memory tensor fingerprints agreed when reconstructed from the files on CPU. The portable files contain the adapters alone. Exact optimizer continuation uses the existing local store. The last sparse matched development slice, four six-fact cases at step 1,000, gave 4/4 full-cache and 0/4 state-only for both arms. Neither arm had reached six-fact training at that check. There was no model scoring after shutdown.

The paired work consumed 2,744.80 charged seconds (45.75 minutes), including drift diagnostics and the interrupted invocation. Fresh conflict diagnostics used 88.72 seconds, and the completed routing line used 823.50 seconds. Total charged worker time was 3,657.02 seconds (1.016 hours). Sampled pressure remained normal, maximum observed swap growth was zero, and peak MLX allocation across all lines was 3.15 GiB. The paired and routing stores occupy 1,234,722,816 and 75,030,528 APFS-private bytes at verification. The original n1 and historical archives remain in place. [Shutdown receipt](measurements/paired-successor/pause.json) · [Charges and verified storage](measurements/paired-successor/account.json) · [Matched adapter releases](../adapters/paired-successor)

To verify the equal-horizon artifacts from this checkout without starting a model or opening a panel:

```sh
.venv/bin/python -m scripts.paired_successor_eval check mixed
.venv/bin/python -m scripts.paired_successor_eval check twin
```

## Paired training and restoration

Both arms start at initialized tensor fingerprint `00425349f44e304a8efbd0bfd68c3f5517c226bf94d1b64a1b16005dace5d041`. The original n1 checkpoint served only in the separate channel-conflict experiment. Each of 5,000 global updates uses four independently generated, exact-length examples and one optimizer step. The candidate keeps only recurrent and convolution state on microbatches 0 and 2. The full-cache twin always retains prefix KV. The six early stages span updates 1–2,000; the final 3,000 cycle uniformly through 3, 6 and 12 facts. The 20,000 rows in the expanded training enrollment are keyed by global update and microbatch. Each includes rendered token hashes, loss positions and length, answer IDs and objective assignment. [Production episode manifest](../research/diagnostics/paired-successor/training.jsonl.gz)

A10's native exact-gradient replay failure remains reproducible. A12 requires exact recovery of saved tensors, optimizer, initialized state, curriculum, next episodes, RNG inputs and immediate logits. A clean process restored the common step-four parent and the third trajectory restarted again at step eight. Across 32 fixed development predictions at step twelve neither the uninterrupted native/native comparison nor either native/restarted comparison changed a greedy answer. The maximum absolute gold-code log probability difference was 0.657 nats between uninterrupted runs and 0.587–0.640 across interrupted/uninterrupted runs. The maximum per-update mean loss differences were 0.0149 and 0.0118–0.0232 respectively. The fixed-order reference supplied two separately computed updates from the same parent. Development at six units was still at floor for GDN-only, which limits this early behavioral comparison. [Complete drift and restoration receipts](measurements/paired-successor/drift.json)

After 500 actual updates per arm, all 2,000 examples per arm matched the expanded counter manifest. The cumulative six-hour ledger had charged 706.3 seconds. Stage-wise measured throughput plus allowances projected 3.42 hours all-in. Equal-horizon adapter-only recovery points accompany the latest two optimizer generations per arm. [Throughput forecast at update 500](measurements/paired-successor/forecasts/00500-00500.json)

## Full-document routing

Three fixed demonstrations precede an independently solved routing document. The question supplies the start station, conditional edges and ordered moves. A registered rule selected three moves from the Base development grid. On 12 original worlds per cell, answer-only scored 7, 6, 5 and 6 correct at depths 1–4; a written trace scored 11, 10, 9 and 6. Structural groups are exclusive to enrollment splits. Holdouts include four moves, previously unseen prose and legal move-order reversals that change the correct answer. [Development selection](measurements/routing-successor/band.json)

K1 and K2 train the same 1,556,480 parameters in layers 12–15. On each of its two visits K2 adds half the block residual. K1 applies the ordinary block. There is no learned bridge. The second visit has its own three convolution/recurrent buffers and its own attention KV; the corresponding KV offsets in each pass advance with the input. The initialized K1 output matched stock exactly. Cached and uninterrupted last-token argmaxes agreed for both pass counts, with relative RMS logit differences below 0.010 on the short path probe. Eight real development-only optimizer updates per arm priced the 300-update pilot; the conservative measured fit forecast was 178 seconds. [Path and gradient checks](measurements/routing-successor/qualification.json) · [Frozen pilot](../research/diagnostics/routing-successor/pilot.json)

The two routing fits completed 300 matched updates each with 1,556,480 shared trainables. Their adapter file SHA-256 prefixes are `0893216582b6` (K1) and `3dd868c1b70a` (K2). Both retained optimizer generations per lineage passed content verification. [Adapter identities](../adapters/routing-successor/release.json)

### Trained routing outcomes

| Full-document condition | Base | Trained K1 | Trained K2 | K2-trained adapter at K1 |
|---|---:|---:|---:|---:|
| Three moves, answer only | 22/60 | 43/60 | 41/60 | 43/60 |
| Three moves, written trace | 41/60 | 37/60 | 42/60 | — |
| Four unseen moves, answer only | 12/30 | 23/30 | 20/30 | 21/30 |
| Four unseen moves, written trace | 19/30 | 18/30 | 18/30 | — |
| Held-out wording, answer only | 10/30 | 16/30 | 16/30 | 16/30 |
| Held-out wording, written trace | 15/30 | 25/30 | 16/30 | — |

The primary K2 advantage over untouched Base was +31.7 points (group-paired 95% interval +15.5 to +47.5). The primary K2-minus-trained-K1 contrast was −3.3 points (−11.9 to +4.8). Enabling two damped visits on the K2-trained weights changed accuracy by −3.3 points (−10.2 to +3.1). Twelve legal move-order reversals are clustered with their original graph across 48 independent groups. The pilot missed the +5-point trained-twin gate.

Answer-only Base, K1 and K2 delivered 0.98, 1.80 and 1.44 correct answers per second. The trained models averaged four output tokens each and every answer terminated below its cap. K1 finished all 60 answers within the per-item K2 deadlines (43 correct); none of its written traces reached a legal final line by those deadlines. With unlimited time within the fixed 48-token cap, K2 traces finished with 42 correct endpoints, including 29 wholly correct paths. K1 produced 37 correct endpoints and 19 wholly correct paths. For K2, the first wrong move among incomplete paths was move one in 5 cases, move two in 16 and move three in 10. On held-out wording K1 trace accuracy rose to 25/30 and K2 trace accuracy was 16/30. Both trained models obeyed the station-label permutation in 11/12 groups and got both original and relabeled answers right in 7/12.

A fitted-K1 development assertion exposed a 0.015625 logit discrepancy caused by projecting only the last hidden position before the vocabulary head. Restoring stock full projection gave exact K1 parity with the trained adapter. Re-scoring the untouched-Base development and confirmation panels under the corrected head changed zero of 354 decoded sequences. The earlier outputs and the failed worker are archived separately. The two fits consumed 63.49 and 78.08 worker-seconds. Routing through corrected confirmation cost 823.50 worker-seconds including controls, pricing and the failed check. The pilot missed the predeclared criterion for further routing fits. [World-level output IDs and timings](measurements/routing-successor/stock-confirmation) · [Paired results and timing frontier](measurements/routing-successor/result.json) · [Path correction](../research/diagnostics/routing-successor/full-head.md)

## Where the conflicted code went

Reanalysis confirmed that all 39 archived six-fact continuations matching neither source gave the recurrent donor higher forced likelihood than the KV code. On eight new worlds in both directions, the original n1 checkpoint freely generated the GDN code 3/16 times, another four-digit code 10/16 times, and a malformed answer 3/16 times. No generation matched KV or a different live unit. Forced scoring favored the donor over KV on 14/16, including 11/13 neither responses. Among the ten valid third-code outputs, the first divergence from the donor occurred at the same digit under unrestricted teacher forcing in nine cases. In one case the separate teacher-forced forward favored every donor digit while free decoding diverged at the fourth digit.

The approximate search covered 135 of 9,000 legal codes (1.5%) per case: both sources, the five other live codes and 128 unrelated codes. The donor ranked first in the subset 13/16 times; the remaining ranks were 2, 5 and 8. Candidates were supplied only after free generation. A conflicting state has two proposed answers and neither is designated the task target. [Raw results](measurements/paired-successor/conflict) · [Grouped analysis](measurements/paired-successor/conflict-result.json)


## Restore and reproduce

From a clean checkout on Apple Silicon, restore the certified text export from the pinned Base snapshot. The default snapshot resolver also checks the local Hugging Face cache. Each routing command verifies the released adapter schema and tensor fingerprint and decodes an actual public development document.

```sh
uv sync --frozen --group figures --group paper
snapshot=$(.venv/bin/python -c 'from loopqwen.model_loader import local_snapshot; print(local_snapshot())')
.venv/bin/python -m scripts.middle_depth_portable restore --arm base --snapshot "$snapshot" --out exports/standalone-middle-576/base
.venv/bin/python -m scripts.routing_successor_export --verify k1
.venv/bin/python -m scripts.routing_successor_export --verify k2
.venv/bin/python -m scripts.routing_successor_report
.venv/bin/python -m scripts.paper_successor_figures routing
```

The memory worker resumes from the local content store, validates its cursor and tensors and alternates the two production arms. This is the exact continuation command for an interrupted fit.

```sh
PYTHONHASHSEED=0 .venv/bin/python -m scripts.paired_successor_run
```
