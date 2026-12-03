#set document(title: "Can local adaptation improve a generalist hybrid decoder?", author: "LoopQwen-MLX")
#set page(paper: "a4", margin: (x: 19mm, y: 17mm), numbering: "1")
#set text(size: 10pt)
#text(size: 18pt, weight: "bold")[Can local adaptation improve a generalist hybrid decoder?]
#parbreak()
#emph[Development evidence on the M3 Pro, December 2026]

On 224 development questions a rank-16 recurrent adaptation of Qwen3.5-0.8B-Base increased completed exact deliveries from 19 to 86 and reduced total batch time from 280.2 to 95.5 seconds. A task-content screen reduced the apparent accuracy gain from 29.9 to 18.3 percentage points. Financial reports, mathematics and instruction following all lost accuracy. The student also assigned lower likelihood to held-out continuous prose. These outcomes reject promotion of this checkpoint under the predeclared broad-improvement criterion.

= Model and comparisons
The training set spans eight sources of supervision, including worked solutions, document-grounded and conversational questions, written requests, tables and free prose. The first fit consumed 768 examples over 384 two-example AdamW updates and 280.52 synchronized optimization seconds. We initialized the 0.8B hybrid directly from pinned upstream Base. Rank-16 adapters on its last twelve layers and a learned residual gate on a second visit to its twentieth layer supplied 4,669,441 trainable parameters. The repeated attention visit has independent history. All comparisons are whole-model effects. We compare the int4 deployment with BF16 untouched Base on identical thinking-enabled prompt IDs, greedy stops and domain-specific token budgets. Thirty-two distinct source groups supply each domain. Interval estimates resample pairs within domain.

#figure(image("development-768.pdf",width:100%),caption:[Exact-delivery differences with paired 95% intervals and a post hoc lexical content screen. The two quantization levels and differing answer lengths both enter the service comparison.])

= Why the strict score overstates the gain
A label-hidden automated review of all 64 visible reading answers found a supported answer in 32/32 student and 26/32 Base outputs, compared with 27/32 and 0/32 on strict delivery. Five correct Base answers were truncated after the correct proposition. One further Base response correctly named the person but gave an incorrect account of a hearing. Both models offered “the Great Plains,” which the passage explicitly supports although the references specify the Midwest or northern region. The automated review uses one adjudicator and covers one development family.

= Retention and compute
Over 32 continuation windows from eight held-out books, mean loss rose from 3.066 to 3.252 nats/token. Over 108 windows from 27 documentation chapters, it rose from 1.699 to 1.845. Both exceed the 0.10 margin. The deployments processed the same 55,163 prompt tokens. They emitted 67,752 and 18,286 non-stop tokens, respectively. Prefill took 23.4 and 24.7 seconds. The decoder took 254.2 and 69.0 seconds. Counting all decoder tokens including stops, aggregate throughput was 266.7 and 267.9 tokens/s. The workload speed difference chiefly reflects how much text each model generated. It leaves speed at matched batch occupancy, precision and answer length unresolved.

Raw answers, scoring source, cost receipts, and regeneration commands are in the accompanying repository. The seven-family quality criterion requires a ten-point macro increase, a lower paired interval above five points, improvements in four families and no family loss above three points. A broad claim also requires independent fit replication, transfer, ordinary-language retention and a content comparison at a longer common reasoning allowance.

#pagebreak()
= Increasing exposure and changing the target
At 3,072 examples the Base-origin learner had seen 131,371 supervised tokens and used 1,098.48 optimizer seconds. Relative to its 768-example checkpoint it repaired 13 answers and spoiled 18. Total exact delivery fell to 81/224. The next fit started from those parameters and reset AdamW. It used checked report arithmetic, verified worked mathematics, explanations, longer written responses and rehearsal. We sampled at most 96 positions per target for hard cross entropy. A pinned 0.8B instruction sibling provided probability targets on user turns and untouched Base supplied them on unformatted prose. On up to 64 of the hard target positions we computed KL divergence over the teacher's top 32 tokens and the combined remaining mass. KL weights were 0.35 for user turns and 1.2 for prose.

After 1,024 further updates, the student scored 70/224. Finance fell from 1/32 to 0/32. On an inventories question it generated the correct operands but subtracted 257.6 from 527.7 to obtain 170.1. The parent had produced 270.1. School mathematics rose from 2/32 to 5/32 and instruction following from 5/32 to 7/32. Commonsense fell from 20/32 to 12/32. Aggregate int4 generation took 111.0 seconds. Preparing 46,518 soft targets used 94.88 seconds, and optimization used 269.26 seconds. The 12.06 MB teacher archive is separate from the serving weights.

= A precision intervention on ordinary language
#align(center)[#table(columns:(auto,auto,auto,auto),
table.header([Weights],[Precision],[Books],[Documentation]),
[Untouched Base],[BF16],[3.066],[1.699],
[Untouched Base],[int4],[3.212],[1.814],
[Parent at 3,072 examples],[int4],[3.231],[1.846],
[Distilled student],[int4],[3.227],[1.844],
[Same distilled student],[int8],[3.093],[1.735])]
Values are nats per reference token. Across the same 140 windows, changing the student from four to eight bits reduced loss by 0.134 on books and 0.110 on documentation. Changing untouched Base from BF16 to four bits alone was sufficient to exceed the 0.10 degradation margin in both collections. At eight bits the distilled student's respective penalties were 0.027 and 0.036. This identifies deployment precision as a material cause of the initial retention failure. The int8 answer-generation tradeoff and transfer to new user requests remain separate questions.
