# LoopQwen v2.1 results

**Verdict.** The mechanism gate **missed**. On three-transition held-out cases the
same weights at K3 solved **+25.83 points** more than at K1, with positive paired
lower bounds in two of three families, but K3 reached only **60.42%** against the
registered 70% absolute bar. The donor-state intervention produced no directed effect,
six-transition cases did not improve at K6, and free-generation accuracy fell. The
memory, curriculum and product branches were therefore not opened.

Selected checkpoint: **step 491, 500,853 processed positions**, pinned as
`pins/mechanism/0.5m` (manifest `921e4d49...`). Gate receipt:
[gate.json](measurements/loopqwen-v21/mechanism/gate.json) · fit receipt:
[fit-500k.json](measurements/loopqwen-v21/mechanism/fit-500k.json) · all per-case
generations: [grades.json.gz](measurements/loopqwen-v21/mechanism/grades.json.gz)

## Registered depth gate

Same checkpoint, same frozen prompts, scored at the depth actually executed. Three
transitions, 40 held-out lineages per family, two renderings, 240 cases.

| Family | K1 | K3 | Difference (paired 95%) |
|---|---:|---:|---:|
| Routing | 39/80 (48.75%) | 56/80 (70.00%) | **+21.25** [+7.50, +36.25] |
| Ledger | 8/80 (10.00%) | 9/80 (11.25%) | +1.25 [−7.50, +11.25] |
| Power | 36/80 (45.00%) | 80/80 (100.00%) | **+55.00** [+40.00, +70.00] |
| **Pooled** | **83/240 (34.58%)** | **145/240 (60.42%)** | **+25.83** [+17.50, +34.58] |

The interval resamples 120 whole lineages, 10,000 draws, seed 21027. Two families
clear +10 points with a positive lower bound. The pooled K3 accuracy misses the
registered 70% bar; the ledger family at 11.25% accounts for the gap. The gate's first
test therefore passes the breadth and interval conditions and fails the absolute one.

The development signal at the milestone was consistent with this: K1 30.6%, K2 52.8%,
K3 66.7% on 36 development cases. It passed the registered early-signal rule
(`K1<K2<K3` and K3 above 50%) and triggered expansion. The run was then stopped at the
500k pin by direction; later generations 694 and 695 are not the selected checkpoint
and are not scored here.

The first analysis pass inverted the sign of the paired difference. The gate JSON was
recomputed from the saved grades with the later depth first; the receipt records
`recomputed_from_grades`, the grades hash and the same 120 lineages.

## Deeper than trained

Six-transition cases, never used for fitting, same prompts at the executed depth.

| Depth | Endpoint accuracy | K6 − K3 (paired 95%) |
|---|---:|---:|
| K3 | 102/240 (42.50%) | — |
| K6 | 84/240 (35.00%) | **−7.50** [−12.08, −3.33] |

The effect is negative and the 50% K6 bar is missed. On three-transition table rows
the depth curve is K1 33.3%, K2 54.2%, **K3 62.5%**, K4 50.0%, K6 40.8%: the loop
degrades beyond the depth it was trained to use. On one-transition cases K1 and K3 are
the same (167/240 and 166/240) while K6 falls to 59/240. Extra passes help up to the
trained depth and then over-iterate; they do not implement a stable transition
operator that generalizes to more transitions.

## Donor-state intervention

Thirty-two routing pairs selected by gold structure. After the first pass the
recipient's final-prompt hidden vector was replaced with the donor's, the recipient's
prompt and anchor were held fixed, and the implied endpoint was computed independently
from the donor's first state through the recipient's remaining legs.

| Condition | Implied endpoint preferred | Mean margin |
|---|---:|---:|
| Unpatched recipient | 19/32 (59.4%) | +0.2291 |
| Donor state | 19/32 (59.4%) | +0.2359 |
| Matched-norm noise | 18/32 (56.3%) | +0.1789 |
| Same-state donor | 19/32 (59.4%) | +0.2310 |

Donor minus unpatched is **0.0** [0.0, 0.0] over the 32 pairs. The swap did not steer
the answer. This is a failure of the registered causal test. It does not by itself
prove that no information is carried: the patch replaces one boundary vector while the
next pass can still attend over the whole recipient sequence, so a distributed carried
state could survive it. What is demonstrated is narrower and is stated that way:
**more recurrent depth improved endpoint accuracy; a single-vector state transplant did
not transfer the computation.**

## Natural answers and free generation

On 380 held-out natural renderings, the probe format moved from 43.42% at K1 to 46.32%
at K3 (+2.89 points, not significant at this size). Unassisted free generation fell
from **21.05% to 13.68%** (−7.37 points). The mechanism-trained checkpoint does not
improve ordinary free-form delivery; its extra passes help the structured probe path
and hurt the unconstrained one.

## Gate disposition

| Registered condition | Result |
|---|---|
| K3 − K1 ≥ +10 points in at least two families | Passed (routing +21.25, power +55.00) |
| Pooled paired 95% lower bound above 0 | Passed (+17.50) |
| Pooled K3 endpoint accuracy ≥ 70% | **Missed** (60.42%) |
| K6 − K3 positive with lower bound above 0 | **Missed** (−7.50 [−12.08, −3.33]) |
| K6 endpoint accuracy ≥ 50% | **Missed** (35.00%) |
| Intervention beats unpatched, noise and same-state | **Missed** (0.0 donor−unpatched) |
| Record anneal and free-generation results | Reported (free generation fell) |

The permitted repair was not used. The miss has three independent causes, and the run
was closed at the selected milestone by direction. Closing without a repair is recorded
as a deviation; no second fit or confirmation cohort was opened.

## What each branch settles

| Branch | Verdict |
|---|---|
| Storage and recovery | **Passed.** 3.12 GiB imported as 25 distinct blobs; all restored hashes matched; staged-write, corrupt-generation, interrupted-cleanup and leased-eviction faults recovered; native optimizer replay exact; v2 archive restored; backup destination recorded non-qualifying. |
| Native decoder | **Passed.** K1 exact; cached and incremental agreement within 1.02%; finite body gradients with frozen prelude/coda/head; K1–K8 cost measured; exact restart. |
| Portable verifier | **Passed.** wasm32 module with no guest imports; 288 gold cases and 15 misspecification variants agree with an independent Python reference. |
| Carried computation | **Partially demonstrated.** Extra passes improve three-transition endpoints by +25.83 points; the causal single-vector transplant is null, so carried-state attribution is unresolved. |
| Deeper-than-trained transfer | **Not demonstrated.** K6 is worse than K3 and below 50%; degradation continues at K4/K6. |
| Working memory | **Not run.** Closed by the mechanism prerequisite. |
| Matched-time curriculum | **Not run.** Closed by the mechanism prerequisite. |
| Broad product quality | **Not measured.** No development or sealed product cohort was opened. |

## Cost

To the selected checkpoint: **491 updates**, **1,598.9 synchronized seconds** of update
work, peak MLX allocation **3.60 GiB**. The held-out gate scored **4,400 generations**
with a peak of 2.09 GiB. The mechanism stage charged **2,412.5 s** for fitting
including pressure-interrupted attempts and **1,802.5 s** for diagnostics, **1.17 h** of
the 5 h mechanism allowance. Decoder qualification charged 99.3 s. The 24-hour core
allowance remains largely unspent because the prerequisite closed the downstream
stages.

The machine hit transient macOS memory-pressure stops during fitting; each resumed from
a verified generation. The supervisor was stopped once the 500k checkpoint was pinned.
No attempt is missing from the charge ledger.

## Reproduce

```sh
.venv/bin/python -m scripts.loopqwen_v21_worlds differential
.venv/bin/python -m scripts.loopqwen_v21_worlds cohorts
.venv/bin/python -m scripts.loopqwen_v21_fit
.venv/bin/python -m scripts.loopqwen_v21_mechanism eval --pin pins/mechanism-0.5m
.venv/bin/python -m scripts.loopqwen_v21_mechanism eval \
  --from-grades docs/measurements/loopqwen-v21/mechanism/grades.json.gz
```

The selected generations, cohort hashes, log cursor and code/data identities are in the
store. The v2.1 run guide is [here](LOOPQWEN_V21.md).
