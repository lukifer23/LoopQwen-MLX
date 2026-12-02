# LoopQwen n1: Qwen3.5-0.8B's own recurrent state

**Question.** Qwen3.5-0.8B is a hybrid: 18 of its 24 layers are Gated DeltaNet (GDN) layers that carry a fixed-size
recurrent state (18.6 MiB per sequence in this model), and 6 are full attention with a KV cache that grows with the
prefix. Does the *native* state carry information across a context boundary, which part of the cache does it, and can
fine-tuning make the compact state carry it? Registration: amendments A7 and A8 (frozen before each stage),
[run guide at the end](#reproduce). Ledger: its own, `docs/measurements/loopqwen-n1/charges/`.

## Answers

| Question | Answer (frozen Qwen3.5-0.8B-Base unless stated) |
|---|---|
| How many sequential lookups can Base do in one forward pass? | About one to two reliably. Routing, few-shot: 81, 51, 44, 33, 25% for 1-5 moves (chance 12.5%); with a written trace 88, 87, 72, 67, 53% |
| Does Base form a running state as it reads? | The linear probes reached at most 40% for the current station at the boundary or at the end of the moves sentence, while the copied start station is ~100% decodable everywhere. The final answer becomes decodable only at the answer position, from about layer 15 (79, 67, 50, 34% for 1-4 moves) |
| Where does information cross a boundary in Base? | Across all exemplar items at 3–24 units: full cache 119–120/120, attention KV alone 93-100% (exemplar format), the fixed-size GDN state alone **0%**, a donor GDN swap 0% on every layer group (60 pairs per size) |
| Can fine-tuning make the GDN state carry it? | **Yes.** 9.3M LoRA parameters, 5,000 updates (about 1.9 hours of update time): GDN-state-only recall **100%, 91%, 51%, 7%** at 3, 6, 12, 24 units, up from 0%. The complete donor-GDN condition reuses the own-GDN predictions with pair order reversed |
| Is it a leak? | Label-shuffle control with the same recipe: 0% at every size, loss at chance |

## 1. Latent serial depth (M1)

Routing worlds, 120 fresh cases per move count, few-shot, greedy. Answer-only accuracy falls to near the floor by five
moves; writing the route out as a trace adds roughly two to three moves of reach (it falls to the same floor by seven).
The strongest linear readout was at the question.

## 2. Layer-by-depth decodability (M2, M2b)

A linear probe (standardised residual stream, held-out structural groups) at each of the 24 blocks. Contrast: the
*start* station is copied and decodes at 80-100% at every layer (92-100% at j=1); the *current* station after j moves must be computed,
and has lower linear-probe accuracy at the last prefix token or at the end of the moves sentence (13-40%). At the answer position
(after the question, teacher-forced `FINAL:`) the answer becomes decodable from **layer 11 for one move (59%, reaching 79% at layer 15) and from layer 15 for two
moves (63%) and, weakly, three (43-50% from layers 15-16)**; layers 11 and 15 are full-attention layers (3, 7, 11, 15, 19, 23 are attention). Best-layer
accuracy tracks the behavioural curve (79, 67, 50, 34%). These readouts leave other representations and computations open.

## 3. Handoff and causal patching of the native cache (M3, M3b)

The caches after the prefix are serialised (per GDN layer a conv state and a recurrent state; per attention layer K and V);
the suffix is then fed as new tokens only. Conditions: full cache, donor's cache, GDN state alone (KV of the preamble only),
donor GDN state, KV alone (GDN reset to the preamble's state), donor KV, nothing, a shuffled-displacement control, and a sweep
that replaces six groups of three GDN layers at a time.

* **Routing carry (M3, 200 pairs):** only 3 pairs were valid (both members correct with the full cache); with the full cache Base is
  no better than with no history (member accuracy 38% vs 42%). Base does not use the prefix in this format, so routing cannot
  test the state (A7 decision branch iii).
* **Recall (M3b, exact 4-digit code, N = 3, 6, 12, 24 units, 59-60 valid pairs each):** full cache and donor-full follow reach 100% on the full-success subset; attention KV alone 93, 95, 97, 100%; donor KV swap follows 93-100%; **GDN state alone 0% at every size** (outputs parse
  at 100%, per-digit match 10% = chance); donor GDN swap 0% and every GDN layer group 0%. Base generated zero exact codes from GDN alone under this protocol.

## 4. Training the native state to carry (A8, A8.1, A8.2)

Objective: run the prefix, keep only the 18 GDN states, give the suffix an empty KV cache, minimise answer cross-entropy
(gradient flows through the carried state into the prefix pass). LoRA rank 16 on every attention, GDN and MLP projection (9,338,880
parameters), AdamW lr 1e-5, 4-episode accumulation, adaptive curriculum (one unit one digit, one two, one four, then 2, 3,
6, 12 units, then mixed 3/6/12), no exemplars, a filler line after the facts so none sits in the 3-token convolution window.

| Updates | 3 units | 6 units | 12 units | 24 units (unseen) | Ordinary QA |
|---:|---:|---:|---:|---:|---:|
| Base | 0% | 0% | 0% | 0% | 46.3% |
| 1,000 | 15% | 5% | 0% | 0% | 53.7% |
| 2,000 | 72% | 39% | 6% | 0% | 56.1% |
| 3,000 | 94% | 70% | 29% | 4% | 58.5% |
| 4,000 | 99% | 86% | 45% | 14% | 61.0% |
| **5,000** | **100%** (95-100) | **91%** (83-96) | **51%** (40-62) | **7%** (3-15) | 63.4% |

GDN-state-only exact-code recall, the same 40 development pairs (80 members) at each checkpoint for a given size; Wilson 95% intervals in brackets. Donor-state swap
follows the donor in exactly the same proportion (e.g. 91% at 6 units, 0% for own), because both calls use the same deterministic inputs in reversed pair order. These are dependent measures. Shuffle control (800 updates, same recipe, answers unrelated to the prefix): 0% at every size, ordinary QA 61%.

**Bars (A8).** GDN-only >= 80% at N=6: **met (91%)**. Donor-follow >= 80% at N=6: **met (91%)**. Shuffle control <= 5%: **met (0%)**.
Ordinary QA within 5 points of Base: met (the metric is lenient, substring containment; it rose from 46% to 63%).
GDN-only >= 50% at unseen N=24: **not met (7%)**: capacity does not extrapolate beyond the trained sizes (<= 12).
Full-cache accuracy within 5 points of Base: **met at N=3 (100%) and N=6 (95%), not at 12 (78%) or 24 (56%)**. Training the
compact state to carry costs the model some of its ability to use the full cache at larger sizes.

## What it shows, and what it does not

* On the fixed development pairs, the tuned model generated the queried code from the GDN-only handoff in 73/80 cases at six units and 41/80 at twelve. Base generated zero under the same protocol. See the [all-member reconstruction](measurements/native-handoff/historical.csv) for the checkpoint, condition and source digest. Exemplar M3b retains parsed codes. No-exemplar A8 retains aggregate scores.
* **Does not show.** Capacity is not measured as a limit: N=12 and N=24 were still improving or untrained. A single task
  (associative recall of random digits), one seed, 40 pairs per cell, greedy decoding, one architecture (LoRA rank 16). Not shown: carrying a
  *computed* state (routing, hidden policy), natural-language multi-turn use, long prefixes (the cost and benefit versus KV
  grow with length), or a comparison with retrofitted recurrence. The tuned model's full-cache ability degrades at large N, so
  this is a trade-off, not a free gain.
* **Corrections.** Early recall evaluation used exemplar-format prompts; the no-exemplar Base baseline (100% full cache, KV-only 79, 78, 55,
  24%, GDN-only 0%) is the right comparison for the tuned arm. The norm-matched isotropic noise control first tried collapsed every
  output and was replaced by a shuffled-displacement control, which partly preserves the own state (9-56% own-correct) and is a weak control.
  The first two training attempts failed by optimisation collapse (learning rate 3e-4 and 1e-4: the base model was destroyed, ordinary QA 46% to
  2%); the recorded repair (lr 1e-5, padded prefix, curriculum) was made after two short diagnostics, and the continuation from 3,000 to
  5,000 updates restarted the curriculum stage (because the 3,000-update checkpoint predates stage saving), which added some
  low-N training. The A8.2 allowance of 9,500 training seconds was overrun (11,276 s charged in total for the stage including the baseline, probes and
  failed attempts); it remains inside the lineage's approved ceiling of 21,600 s.

## Cost and reproduce

Charged for the lineage: measurement 3,268 s of 21,600; training 11,276 s of 21,600 (about 4.0 GPU-hours in total). One GPU lease, device
asserted `Device(gpu, 0)` in every worker, base weights never modified (adapters only; adapters-off logits identical to Base, max abs 0.0).
Checkpoints (two generations, adapters and optimizer): `checkpoints/loopqwen-n1/{main,shuffle}/` (git-ignored); evidence and per-case records in
`docs/measurements/loopqwen-n1/`.

```sh
.venv/bin/python -m scripts.loopqwen_n1 m1 --n 120        # latent serial depth
.venv/bin/python -m scripts.loopqwen_n1 m2 --n 600; .venv/bin/python -m scripts.loopqwen_n1 m2b --n 500
.venv/bin/python -m scripts.loopqwen_n1 m3 --n 200        # routing handoff
.venv/bin/python -m scripts.loopqwen_n1 m3b --n 60        # recall handoff and patching
.venv/bin/python -m scripts.loopqwen_n1_baseline          # Base, no exemplars, padded prefix
.venv/bin/python -m scripts.loopqwen_n1_train --tag main --steps 3000       # resumable; then --steps 5000 --eval-at 4000,5000
.venv/bin/python -m scripts.loopqwen_n1_train --tag shuffle --steps 800 --shuffle --eval-at 800
.venv/bin/python -m scripts.paper_n1_figures
```

## Next, in order of information per hour

The subsequent A10/A11 stage priced the serving grid, tested a full-history policy prerequisite and deferred the matched pair at its fixed budget. [Current decision and measured frontier](NATIVE_HANDOFF.md)

1. **Computed state, not copied.** Repeat the training with the routing and hidden-policy carry tasks (state must be *computed* before it is
   stored), with a mixed objective so full-cache ability is not lost.
2. **Capacity and scaling.** Train with N up to 48 and longer prefixes; measure bytes of GDN state versus KV across prefix lengths and the
   crossover where the compact state is the cheaper carrier.
3. **Real text.** A natural-language multi-turn correction task, compared with full-history and suffix-only Base arms (labelled), then the
   retrofitted-recurrence baselines from the literature.
