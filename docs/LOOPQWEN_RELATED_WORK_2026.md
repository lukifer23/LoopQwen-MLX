# Related work: adapters that add looping to a frozen model (read 2 December 2026)

**Status.** Literature review, no new measurement. Every number below comes from the papers' HTML
versions; the PDFs were not text-extractable. Only the first ~40k characters of each paper were read
verbatim, the rest came from model-extracted summaries, so such figures are marked **[S]** and must be
checked against the full PDF before they are cited in the paper. Community model cards (Gemma-4-31B
"Loop-Compact", "Looped Qwen3.8-27B") are self-published, unreplicated, and not used as evidence.

## What the serious papers say

| Paper | Setup | Result | Caveat |
|---|---|---|---|
| Shapiro, [2608.11233](https://arxiv.org/abs/2608.11233) | Qwen2.5-0.5B-Instruct, layers 6-17 looped; rank-16 LoRA over block + bridge (6.0M params) on frozen weights, vs a 180.6M full-block variant | Adapter 83.8% vs full block 84.0% on synthetic chain composition; holds ~70% to depth 18 (~1.5x supported depth); ARC non-inferior (3-pt margin); learned halting failed (9.1% correct) | No data/token-matched non-looped fine-tune; single seed; synthetic tasks; compute unmatched |
| Berghaus et al., [2611.07736](https://arxiv.org/abs/2611.07736) (RELOAD) | Damped loop `h <- h + (1/K)(G(h)-h)` over a shared middle block; Qwen3 0.6/1.7/4B and encoders | Longer-reasoning gain over the same-recipe single pass: 70.6 -> 85.7 (Von); Qwen3-0.6B 48.1 -> 55.2, 1.7B 57.7 -> 60.2, 4B 62.0 -> 72.1. LoRA keeps +13.2 of +15.1 **[S]**. A *gated* update gains nothing even fully fine-tuned **[S]**; "the update rule, not the restriction to adapters" decides. Training loops, not post-hoc, is needed (training-free damped loop helps only after loop training) | Templated stories; causal decoders gain much less "for reasons we have not isolated"; appendix table sourced from a summary |
| Sukthanker & Cameron, [2610.42030](https://arxiv.org/abs/2610.42030) ("No Free Loop") | Qwen3 / Qwen3.5 0.8B-9B, loops over an 8-layer window, twin trained on identical batches | Equal-parameter test: Qwen3.5-0.8B 44.2 -> 48.3 (p<0.001, 4 seeds; another table says 45.1 -> 48.0, unresolved); 4B and 9B no significant gain under any recipe incl. LoRA SFT+RL. Equal-FLOPs test: loop wins only at 0.8B. Training-free Qwen3-8B loop loses to Qwen3-14B at 1.3x cost | Code unreleased; several results 1-2 seeds |
| Song et al. (LEV), cited in 2611.07736 | Gated loops + LoRA on Qwen3.5-0.8B | No gain (as reported by the citing paper, not read) | secondary |

## What we should take from it

1. **We lack the twin control.** Both depth-loop papers anchor their claims on a *twin trained on the same batches in the same order for the same steps, minus the mechanism*. Our n1 result compares against untouched Base and a label-shuffle control, which rules out leakage but does not separate "the carried state helps" from "any fine-tune on this data helps". The ordinary-QA rise (46% -> 63%) is a symptom of exactly this gap. Next n1 arms need a same-recipe LoRA twin (full-cache training on identical episodes).
2. **Two-test protocol.** Test 1: equal parameters against the twin. Test 2: equal cost. Our product claim ("18.6 MB fixed state vs growing KV") is a cost claim and has never been run as an equal-memory or equal-latency comparison against a *trained* full-cache model with matched budgets, only against untouched Base.
3. **The update rule is the lever.** The one controlled comparison available says damped (Euler-style) updates retrofit and gated updates do not. Our d1 repair (LayerNorm plus state noise made the transition contractive) is the same family of idea, which is mild corroboration. A depth-loop arm should use the damped form and a zero/identity-initialised bridge (we already do).
4. **Small models are where looping pays.** The evidence says gains exist at 0.6-0.8B and fade by 4B-9B. That fits our target (Qwen3.5-0.8B) and argues against over-reading any result at this scale as general.
5. **Extrapolation has a ceiling near 1.5x trained depth** (2608.11233; RELOAD reports more but on templates). Our unseen-24-unit recall of 7% after training to 12 is consistent. Report extrapolation as a ratio to the trained maximum, and train to a wider range before testing it.
6. **Halting heads fail; forced depth and post-hoc controllers work.** Do not build a learned halting head; a controller fitted on CPU after training (adds no parameters) did match fixed depth.
7. **Joint training degrades earlier capability.** 2608.11233 records that joint acquisition of a second operation dropped retained accuracy; we see the same pattern (full-cache recall falls after state training). This supports the mixed objective we already planned and makes it a requirement.
8. **Use a pre-registered non-inferiority margin for retention** (they use 3 points on ARC) instead of our lenient substring-containment ordinary-QA guard.
9. **Middle-block loops are cheap** (4 passes < 2x time in RELOAD; 1.25-1.29x for 2 passes in No-Free-Loop). Cost must be reported in time as well as layers.

## What we should not take from it

- The community "major results" for Gemma 4 31B and "Qwen3.8-27B" adapters: unverified, and the one description we found reports shorter thinking, not more passed tests.
- That depth looping and our carried-state mechanism answer the same question. They do not: depth loops spend extra compute within a pass; our state carries information across a boundary. They are complementary and the comparison should be made on cost.

## Registered next steps (nothing run; each needs a frozen amendment before fitting)

1. **n2 (twin and cost).** Repeat the n1 recall task with (a) a same-recipe full-cache LoRA twin, (b) the carried-state LoRA, both on identical episodes and steps, with a mixed objective for (b); report recall, a 3-point-margin non-inferiority retention test on a real multiple-choice panel, and an equal-memory comparison (state bytes vs KV bytes at each prefix length) including the crossover length. Seeds: at least 3 for the headline size.
2. **r1 (depth loop on Qwen3.5-0.8B).** Damped middle-block loop with shared-rank LoRA on the GDN/attention layers, identity-initialised bridge, K in {1,2,3,4} forced, trained on the routing/ledger tasks with its unlooped twin, then the two-test protocol. This directly tests the 0.8B claim from 2610.42030 on our checkpoint and our tasks and reuses the n1 training stack (`scripts/loopqwen_n1_train.py`).
3. **Computed carried state** (routing, hidden-policy pairs), as previously planned, now with the twin as its first comparator.
4. Verify the **[S]** numbers against the full PDFs before any of them enter the paper.

Cost expectation: n2 about 3-4 GPU-hours with three seeds at reduced updates; r1 comparable. Both stay inside the Metal-only, single-lease, adapters-only rules.
