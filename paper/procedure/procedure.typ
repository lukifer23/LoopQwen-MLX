#set document(title: "Can a small hybrid decoder revise only the decisions affected by new evidence?", author: "LoopQwen-MLX")
#set page(paper: "a4", margin: (x: 21mm, y: 20mm), numbering: "1")
#set text(size: 10pt)
#set heading(numbering: "1.")
#text(size: 20pt, weight: "bold")[What changes after an amendment?]
#linebreak()
#text(size: 13pt)[Controlled writer, reader and verification experiments on Qwen3.5-0.8B]
#parbreak()
#emph[Open development report on one 18 GiB M3 Pro. December 2026.]

= Question and endpoints
Can a model read a procedure before it knows the questions, correctly revise an affected decision, and preserve a neighboring decision? We count a source group only when it solves both future questions against both editions. All short generated answers are retained. The prospective minimum gain was five absolute points over a matched one-pass twin with a paired 95% interval excluding zero, replication, and at most three points of ordinary retention loss. A systems claim also requires success within two points and at least 20% lower latency or resident history bytes at sixteen queries per source. Neither low latency at floor nor a marginally correct single answer earns either claim.

The historical native-state result answers a narrower question. Tuned Qwen recovered 41 of 48 explicit codes through a tuned native recurrent-state writer and reader; Base and the crossed interfaces each recovered zero. We preserve that finding. Our experiments ask about executing and amending a procedure. The previous routing, native-state, cost, V2.1 and RSI panels are open development evidence. We did not resume the paused memory pilot.

= Routes and the cost of reconsideration
We joined archived R1 predictions by exact request ID and parsed each final line and trace against the public graph. Among 60 three-move questions from 48 graphs, K1 short solved 43 and the Base trace endpoint solved 41. Their correctness-aware union reached 56. A deployed rule required the start, trace length, legal labels and agreement between endpoint and final line. Checking the first transition reached 51; checking every transition reached 55. All 120 final lines parsed. The two decodes took 23.84 and 33.15 seconds. First-check selection scored 19/30 on unseen wording and 18/30 at depth four, versus 16 and 23 for short K1. A first correct move gives limited evidence about later moves.

On independent fresh splits, we mined seven solver-certified disagreements for training. Three had a correct short proposal and a wrong trace endpoint. Each twin saw every accepted row. A separate 30-request panel comprised 24 graphs at depths two through four. K1 short solved 22. Partial checking rescued five and spoiled two; full checking rescued four and spoiled zero. At the same number of selected traces the longest-prompt rule rescued four and spoiled four. These selectors had already paid to decode the trace. The direct executor solved all 30 from structured graph inputs. These costs omit text-to-graph extraction in an unstructured deployment.

#figure(image("rescues.pdf", width: 100%), caption: [Changes from the short answer on the fresh routing panel. Each depth has eight independent graphs and ten requests. A reversal shares its source graph.])

= Spending depth while writing or reading
Layers 12–15 form one shared block. The trainable rank-16 adapters contain 1,556,480 parameters. Each of two visits applies half the block residual. Each attention visit maintains its own KV cache and each gated DeltaNet visit its own convolution and recurrent state. A virtual visit never advances another visit's position. When only one visit wrote the source, both visits of a deep reader begin from the same first-visit history in independent cache objects. A shallow reader uses the first visit's history and the coda state left by its writer. Thus this design compares four explicit schedules on identical weights.

The two-slot instrument poses independent queries after the evidence boundary. A deterministic eight-valued message maps to at most eight distinct answer pairs with fixed reader information. With uniform independent targets the joint ceiling is 8/64. Two eight-valued symbols encode all pairs; real-valued logits have a different capacity. A circular-tape reference agreed with arithmetic on 14,400 enumerated combinations. We measured neutral shifts, two edits, reversal, dispute and missing evidence separately. The 32 primary worlds used a single material edit.

The K1 and recurrent fits began from identical weights, saw identical rows for 192 steps and consumed 24.89 and 28.37 synchronized optimizer seconds. A continued K1 reached 221 steps in 28.46 seconds. Base, prior K1, matched K1, the four same-weight schedules and the time-matched arm all scored 0/32 complete groups. The four recurrent schedules each delivered 18/128 correct individual answers; matched and time-matched K1 delivered 11 and 21. Untouched Base delivered one under strict formatting. In one world Oak should stay E while Maple moves D to E. The K1 twin changed its Maple response from A to C and held Oak at C. The recurrent model answered A on all four forks. Generating a revision alone cannot establish selective rule use. With no discordant groups, the exact 95% upper bound on discordance is about 10.9%; a five-point underlying effect remains unresolved.

#figure(image("crossings.pdf",width:70%),caption:[Complete groups and service time per group on the same recurrent weights. Times charge both evidence editions and both reader forks.])

= Consequence-supervised episodic memory
Each 32-token chunk passes through the frozen first twelve layers. Sixteen slot queries attend to these hidden rows, a gated residual update writes 128 BF16 values per slot, and the producer exits. A new process reads a safetensors artifact containing only the bank and constant format and weights metadata. A global projection expands the slots into sixteen input positions before the public query. The bank contains 4,096 raw bytes, 4,285 serialized; the shared projection, reader and query cache are additional costs.

The answer loss averages four ordinary-vocabulary cross-entropies. For unequal answers, bidirectional hinge losses require the first correct answer token to exceed the alternate edition's token by one nat on its own edition. For unchanged answers a symmetric full-vocabulary KL on the initial answer distributions penalizes drift. The paired objective adds 0.20 times the mean hinge and 0.05 times the mean KL. The comparison arm uses answer loss alone. Both runs saw 96 independent paired training groups and consumed about 34 seconds in the fitting loop.

On sixteen fresh material groups, answer-only and paired writers both scored 0/16. Their own banks solved 8 and 6 of 64 individual questions. An edition swap produced 6 and 6. An unrelated bank gave 7 and 7. A zero bank made all continuations malformed for both models. A trained interface can govern the ability to emit an answer in the intended format while conveying insufficient usable information about the requested edit. These interventions do not distinguish every form of discarded or inaccessible information.

= Practical systems and limits
The executable dial parser answered all 256 development questions across 64 source lineages. The source-open installed policy system stored immutable parent-linked editions. On invented purchasing data, charging a new transport allowance reduced Ash's cap from 14,700 to 14,300 dollars and changed a 14,500-dollar offer from accept to decline. Birch retained the original policy and accepted. A departure-time request with no supported operation returned unsupported. The emitted evidence consists of stored source clauses. Clean installed Git queries followed both parents of a real merge. Formal parsing makes this a bounded workload; natural-language transfer requires independent evaluation.

All model effects versus untouched Base are whole-model effects. A loop comparison against its equally trained twin addresses architectural merit under matched examples. Schedules on shared weights diagnose computation within one checkpoint. The 221-step arm compares update wall time. The instrument uses single-seed open development data and strict short-answer prompting; its outcome sets no bound on all possible objectives or training horizons.

= Reproduction
The P1 registrations, cohort manifests, model deltas, per-request generated tokens, worker ledger, source identities, restore commands and clean installed demo transcript are indexed in the repository's #raw("docs/PROCEDURE.md"). Rebuild the figures and group scores with #raw("python -m scripts.procedure_report"). The native-state manuscript remains the reference for the earlier code-recall experiment.
