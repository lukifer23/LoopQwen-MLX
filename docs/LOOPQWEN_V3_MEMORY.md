# LoopQwen v3 memory lineage (m1): hidden-history ledger

**Question.** Can a compact learned recurrent state preserve information that the current *visible* state
shows nowhere but a later operation needs? **Short answer: the state does carry the hidden policy,
and removing it destroys the answers, but the executor is not accurate enough to clear any registered bar.
Clean execution: fail. Causal carry: partial (preserved, not reliable). Language integration: not run (its gate
was not met).** Registration: amendment A6 (frozen before any model touched the panel; panel digest
`9c6e601c4cb9…`, [summary](measurements/loopqwen-v3/memory/panel-summary.json)).

## Fixture, reproduced first with both independent references

One bolt at $2, other lines empty. Prefix A adds a persistent 10% total discount, prefix B 20%.
Both leave stocks [1,0,0], prices [2,3,2], visible total $1. The identical suffix receives two bolts:
**$5 and $4** from `execute` and `execute_alt`. The old carry generator rejected identical displayed
states and excluded `discount`, the only template that generates total-level operations (test
`test_hidden_policy_fixture_…`).

## Frozen panel (new data; original benchmark and locked panels untouched)

Pairs share every suffix operation, the query and the roster; prefixes differ by one balanced edit
(percentage / discount-vs-fee / order of two total operations; 300 each on hp3, 67/67/66 on hp6).
hp3 150 pairs (24 groups: three-operation hidden-policy programs have a small group space), hp6 200 pairs
(188 groups, prefix 3 + suffix 3, unseen length), controls vis 100 (visibly different), noeffect 100
(identical visible state, queried answer identical), unseen 100 (percentage 15, absent from every fitting
case), relabel 100, six 300 single six-operation cases; dev 100+100 pairs from separate groups. Every
rendition (typed, two wordings) states the persistence rule. Tests assert identical suffix signature and
text within every pair, identical visible state (or different, for vis), reference-verified answers. The
model receives no group, pair or lineage id. Train/dev use all primitives and templates on 1-3 operations with
the 760 panel groups excluded.

## Executor (clean typed interface)

Fixed-size state (8 x 48 floats), one shared transition, typed starting facts and typed operations (kind,
item, target, continuous value encoding so 15% is representable). References create labels, legal cases
and grading; they never apply a transition (test). Supervised readouts (never fed back as state): stock, price,
subtotal, total (1,000-class) and an ordered six-slot pending-policy queue (type + percentage). LayerNorm on the
state and training-time state noise 0.1 (the repair found for routing in d1). Streamed training data: 60,000
episodes per depth (the earlier d1 ledger failure at step one did not recur: 99% exact total at step one
here). Stopping: segments of 4,000 steps to 24,000, stop at dev hp3 >= 60%; missing it, locate the first failing
operation and make one repair. Both arms hit the cap.

## Results (test panels, each arm scored once; arm A original, arm B the single repair)

Arm B = arm A plus 20,000 tiny-subtotal floor-sensitive episodes per depth in half of every batch (the mined
hidden-policy pairs barely entered training: 6 pairs, because every group that can form them is held out).

| Panel (arm B) | Pairs / groups | Both correct, normal | Boundary reset | Per-step reset | Snapshot-only | First suffix op only | Noise matched |
|---|---|---:|---:|---:|---:|---:|---:|
| **hp3** (bar 60%) | 150 / 24 | **24.7%** | 0% | 0% | 0% | 23.3% | 0% |
| **hp6** | 200 / 188 | **1.5%** | 0% | 0% | 0.5% | 1.0% | 0% |
| unseen (15%) | 100 / 39 | 11% | 0% | 0% | 0% | 6% | 0% |
| relabel | 100 / 22 | 19% | 0% | 0% | 0% | 20% | 0% |
| vis (visible differs) | 100 / 58 | 28% | 6% | 4% | 4% | 23% | 0% |
| noeffect (answer must not change) | 100 / 58 | 97% | 100% | - | 90% | - | - |

Arm A (original): hp3 11.3%, hp6 0.5%, unseen 9%, relabel 8%, vis 31%, noeffect 98%.

- **Is the state carrying the hidden policy? Yes, partially.** On hp3 the decoded pending-policy differs between
  the two members in 100% of pairs, policy types are 100% exact (percentage error 1.3 points against 5-10 point
  edit gaps) and both members within 2.5 points in 66.7%. A boundary reset (fresh encoding of the visible
  stocks and prices) and the snapshot-only arm score 0% complete pairs (zero is guaranteed by construction for a
  deterministic snapshot arm). Normal minus boundary reset: **+24.7 points, group-paired 95% lower bound +17.5**
  (arm A +11.3, +6.3). Exact float32 roundtrip: max abs difference 0.0. Edits: percentage 35.6%, kind 30.4%,
  order 13.2% (order-of-effects is the hardest).
- **Why it still fails: arithmetic precision compounding with depth, not memory.** Dev anatomy: boundary state
  fine (stock/price 100%, policy types 100%); after the suffix subtotal is exact 59-84% and, given the right
  subtotal, the folded total is wrong 29-54% of the time. On six-operation cases complete-state accuracy is
  **99.3, 91.3, 76.7, 58.3, 36.0, 20.7%** by step (arm B; arm A 98.0, 92.0, 76.0, 56.3, 40.3, 18.3%), total MAE 0.01 to
  2.0, so the 50% six-operation bar is missed (20.7%, lower bound 16.2%). First failing operation (arm B):
  receive 81, ship 44, reprice 43, line discount 35, transfer 25, total discount 17, total fee 15 cases: line
  operations that change the subtotal dominate, not the total-level ones. On hp6 the policy queue itself degrades
  (types exact 49.5%, percentage MAE 6.4): slots 4-6 are never trained because fits stop at three operations (a hypothesis: queue length at six operations was not ablated).
- **Bars.** Memory claim (hp3 and hp6: pairs >= 60%, positive lower bound over boundary reset, directional swaps
  >= 60% each way): hp3 24.7% pairs, lower bound positive (+17.5), directional swaps 51.3 / 44.0% -> **fails**; hp6 fails
  (1.5%). Depth benefit (normal minus first-op-only): +1.3 points, lower bound -7.5 on hp3, but **uninformative**: 106 of 150 hp3 pairs
  have a one-operation suffix, where the two conditions are the same computation (on the 44 pairs with a two-operation suffix:
  36.4% vs 31.8%, +4.6); +5.0 (lower bound +0.9) on unseen. Unseen primitives (15%): 11% versus 24.7% on seen ones, i.e. neither a new rule learned nor a
  clean composition. Directional swap note: with an identical suffix a swap is the other member's normal run, so it
  tests consistency of the state, not an independent mechanism; invariant fields (stocks, prices) are preserved
  92.7 / 96.7% of the time on hp3.
- **Worked pairs** with reference and model-decoded fields at every step (six pairs: three hp3, three hp6) are in
  `eval-{a,b}.json` under `worked_pairs`; the first pair differs only in the first total fee (5% versus 10%, then a 10% fee and a
  receive of 3 for both); the references give totals 16 and 17 and arm B decodes 16 and 16, i.e. it fails to separate them.

## Verdicts

| Link | Verdict |
|---|---|
| Clean execution (>= 50% complete state at six operations) | **Fails**: 20.7%; step one 99%, drift past training depth |
| Hidden state preserved across the boundary | **Supported by diagnostics, not by the answer bars**: policy distinguished 100%, boundary reset loses all pairs |
| Causal memory claim (60% / lower bound / 60% swaps) | **Not earned** (24.7%, +17.5 lower bound, 51/44%) |
| Language integration (frozen Qwen reader, bridge, termination target, Base arms) | **Not run**; its gate (memory claim, depth benefit, six-op bar) was not met. No integrated claim |
| Adaptive curriculum, sealed Base comparison | Not earned, no GPU time |

## What this changes, and next

The memory idea is not refuted (one seed, one architecture, a typed clean interface and synthetic ledgers; hp3 has only 24 groups): the representation holds ordered pending effects and removing them is fatal. The binding
failure is exact arithmetic compounding over operations beyond the three trained depth (and a queue never trained
past three entries). Suggested next experiment (register first): keep the same panel, train with longer *own-state*
unrolls (curriculum over unroll length with state noise on training programs of up to three operations replayed
repeatedly, or truncated-BPTT over concatenated episodes) so drift is penalised, and give the subtotal a structured
(digit-wise or table-lookup) update; test the pair bar before any text work. The routing d1 result shows a contractive
transition composes when the transition is a pointer lookup; the ledger transition is arithmetic.

## Cost and restore

m1 charged **397 s** (diagnosis ~200 s through the first fit and anatomy; repair and evaluation ~200 s) of the 900 + 2,700 s authorised,
within the 3,267 s the 7,200 s mechanism ceiling left; mechanism 4,330 of 7,200; all native attempts 4,865 of 28,800. One
GPU lease; device asserted in fit, eval and diagnosis; Base untouched; historical store and papers untouched. Checkpoints
(two generations each, panel digest and arm bound on restore): `checkpoints/loopqwen-v3/memory/ckpt/{a,b}`.

```sh
.venv/bin/python -m scripts.loopqwen_v3_memory build                # freeze the panel (CPU)
.venv/bin/python -m scripts.loopqwen_v3_memory fit --tag a           # arm A
.venv/bin/python -m scripts.loopqwen_v3_memory fit --tag b --repair  # the single repair
PYTHONPATH=. .venv/bin/python scripts/loopqwen_v3_memory_diag.py a   # dev-distribution anatomy
PYTHONPATH=. .venv/bin/python scripts/loopqwen_v3_memory_devdiag.py b
.venv/bin/python -m scripts.loopqwen_v3_memory eval --tag b          # scores test panels once
```

Honest process notes: a script's own checkpoint directory had to be renamed after arm A was saved (arm A's state
file was patched once with its arm and panel digest so the new identity binding accepts it); the repair's mined
hidden-policy pairs were nearly empty by design of the group split and the gain comes from the floor-sensitive small-value cases.
