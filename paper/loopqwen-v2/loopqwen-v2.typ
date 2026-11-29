#set document(title: "LoopQwen v2: Does a second visit improve decisions?", author: "LoopQwen-MLX", date: datetime(year: 2026, month: 11, day: 29))
#set page(paper: "a4", margin: (x: 19mm, y: 19mm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.68em)
#set heading(numbering: "1.")
#let ink = rgb("#204656")
#show heading: set text(fill: ink)
#let percent(x) = str(calc.round(x * 100, digits: 2)) + "%"
#let points(x) = str(calc.round(x * 100, digits: 2))
#let folder = "/docs/measurements/loopqwen-v2/"
#let first = json(folder + "dev/base-k2/decision.json")
#let depth = json(folder + "dev/k1-k2/decision.json")
#let family_table(dec) = {
  let rows = ()
  for (family, r) in dec.primary.families {
    rows += (family, percent(r.base), percent(r.candidate), points(r.delta), "[" + points(r.paired95.first()) + ", " + points(r.paired95.last()) + "]")
  }
  table(columns: (1.45fr, 1fr, 1fr, 0.8fr, 1.35fr), align: (left, right, right, right, right), stroke: 0.35pt + luma(180), inset: 5pt, table.header([Family], [Base], [K2], [Δ pp], [Paired 95%, pp]), ..rows)
}
#text(size: 23pt, fill: ink, weight: "bold")[LoopQwen v2]
#linebreak()
#text(size: 15pt)[Does a second visit improve decisions?]
#parbreak()
Research draft · 29 November 2026 · Native Apple MLX · LoopQwen-MLX

= Question and design
Can a small decoder carry evidence through a requested operation and deliver the supported result? The published v1 loop gained 2.08 percentage points on a four-family screen with unresolved parity. On identical update-576 weights, one, two and three block passes solved 10, 5 and 3 short requests. A second pass recovered an edited fact on a book but missed the requested subtraction. We preregistered a new whole-model comparison with pinned, untouched Qwen3.5-0.8B-Base, and a separate comparison of two real execution depths at identical fitted weights.

We add 737,280 trainable parameters. The prelude stays frozen. Four tied layers (12–15) produce the first exit. A second visit uses the learned input anchor and separate hybrid histories. The suffix receives the first exit plus a learned rank-32 correction from the state difference, conditioned on the first exit. Zero initialization reproduced the parent one-pass logits at both depths. Both exits receive final-answer supervision. Ordinary Base distribution matching and a correct-versus-swapped token margin supplement cross-entropy. All model inference and updates ran on an 18 GiB M3 Pro.

Six families have equal weight. A source receives the mean of its variants. We resample paired sources 10,000 times within family and take a percentile interval. Greedy generation uses identical BF16 prompts, active reasoning, tool schemas and callbacks at 512 tokens per generation. Tool credit requires a semantically grounded executed call, the verified observation, a supported answer and any own-history follow-up. Code uses hidden executable tests. Language uses one masked rubric review. We enrolled separate 480-source confirmation and replication cohorts, a 120-group longer-allowance subset in each, and 2,000 public parity items.

= First fit
A fixed 590,073-position fit used 40% ordinary material, 35% evidence decisions and 25% tool trajectories. The 24-source development macro moved from #percent(first.primary.macro.base) to #percent(first.primary.macro.candidate). The 6.25-point gain missed eight points, with one additional complete tool source and zero additional supported edited-document sources.
#family_table(first)

The 95% macro difference interval spans −16.67 to +27.08 points. The benefits on reasoning and knowledge coexist with worse chat and documents. On the timesheet edit the candidate repeated all four facts, then subtracted one person's two days instead of comparing totals. On the rental it multiplied 17 by 6 correctly, then called 102 dollars the nightly rate. Given the verified observations it delivered one of four correct tool answers, compared with three for Base.

At identical weights the strict changed-document/tool diagnostic was #percent(depth.strict_diagnostic.macro.base) at K1 and #percent(depth.strict_diagnostic.macro.candidate) at K2. The second visit lost the edited permit, where K1 added the extension correctly. The 95% change interval was −37.5 to 0 points. Across all openings K1 took 22.50 warm seconds and K2 took 26.04. The complete K2 recipe produced 1,318 tokens compared with Base's 13,271. Lower latency accompanied much shorter thinking spans.

#pagebreak()
= Registered correction and stop
#let correction = json(folder + "correction/base-k2/decision.json")
#let second = json(folder + "correction/k1-k2/decision.json")
Twelve disjoint fit-only arithmetic openings supplied seven semantically correct first actions and five observed failures. We replayed those failures, then trained from the same verified v1 one-pass exit on 360,511 positions with supervision on visible supporting figures, unit scope, comparison across periods and CSV column direction. The fixed update-676 checkpoint faced 28 new development sources, including six tool sources and six document sources. Both training streams had identical wording across counterfactual source pairs after masking numeric values. The correction's regional edits had a frequent numeric label: 110 of 125 fitted regional sources yielded a margin of three after the edit.

#family_table(correction)

The macro was #percent(correction.primary.macro.candidate) at K2 and #percent(correction.primary.macro.base) for untouched Base. The difference was −9.72 points (paired 95% interval −23.61 to +2.78). Relative lift was −28% [−60%, +14.29%]. No complete tool job or supported edited-document answer moved from failure at Base to success at K2. The ordinary preservation screen passed. The first miss permitted one correction. The second miss closed the development branch.

K2 answered one of six tool jobs and Base two of six. On the freight invoice the correct calculation was $7 times 16 - 9 = 103$. K2 requested `7*16+9`, received 121 and answered 121 dollars. On the own-history follow-up it requested `121/2`, received that exact fraction and still delivered “121 dollars each.” Base gave the correct opening value but its submitted equations were rejected. These failures distinguish operand roles, executable syntax and delivery from an observation. On the shuttle chat Base asked which station and destination the user meant. K2 invented a road and a parking lot.

With verified facts supplied, Base delivered seven of twelve supported document answers and K2 one. Given the same verified tool result, Base delivered four of six opening answers and K2 three. These diagnostic deliveries do not earn primary credit.

On the same correction weights, K1 scored #percent(second.strict_diagnostic.macro.base) and K2 scored #percent(second.strict_diagnostic.macro.candidate) on the combined edited-document and executed-tool diagnostic. The change was −8.33 points [−25, 0]. K1 gave the winning team's adjusted score of 21. K2 gave its raw score of 23. The second visit brought no fixes, no ordinary macro change and no common-deadline advantage. K1 used 27.55 warm seconds and K2 32.30 across all openings. Base took 229.90 seconds. Failures charged their deadline yielded a mean time to correct of 11.95 seconds for Base and 12.30 seconds for K2.

= Scope and reproducibility
The initial document prompts measured 48–63 tokens on the first screen and 64–76 on the correction. The two screens use different sources. Each measures a whole-model effect against untouched Base. Only the within-checkpoint comparisons address the second visit. Neither fit earned a sealed comparison. Broad public parity, a lower confidence bound of 15% relative lift, longer outputs, long documents and cross-seed replication remain unresolved. The small development family intervals, single masked language reviewer and numeric concentration in part of the training stream limit inference.

A future study could vary whether a quantity is a charge or discount and require a follow-up from the actual tool result. Score complete jobs on fresh sources. Separate trials with identical verified operands or observations could locate errors in operation choice and delivery.

#let ledger = json(folder + "worker-manifest.json")
The settled native ledger records #str(calc.round(ledger.total / 3600, digits: 2)) hours across #str(ledger.attempts.len()) attempts, including stops and retries. Confirmation used zero worker time. All 33 affected tests passed with the native resource guards enabled.

Both fits retain two optimizer generations. Offline CLI replays from installed wheels reproduced prompt and generated IDs, real tool observations and both user exchanges. Data order, source indexes, registration, masked grades and item timings are archived. The v1 release is tagged `paper-v1.0`. The pinned Base, v1 parent and both terminal v2 depths remain available locally. For restore commands, outcomes and historical export recovery, see `docs/LOOPQWEN_V2.md`, `docs/LOOPQWEN_V2_RESULTS.md` and `docs/STORAGE.md`.
