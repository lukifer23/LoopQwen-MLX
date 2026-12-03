#set document(title: "Can local adaptation improve a generalist hybrid decoder?", author: "LoopQwen-MLX")
#set page(paper: "a4", margin: (x: 19mm, y: 17mm), numbering: "1")
#set text(size: 10pt)
#text(size: 18pt, weight: "bold")[Can local adaptation improve a generalist hybrid decoder?]
#parbreak()
#emph[Development evidence on the M3 Pro, December 2026]

We trained a recurrent adaptation of Qwen3.5-0.8B-Base on one M3 Pro and evaluated seven domains with fixed prompt tokens, stopping policy and source groups. At 2,048 preference updates the eight-bit student delivered 97 exact answers in 132.0 seconds on 224 development requests. Untouched ordinary-depth BF16 Base delivered 19 in 280.2 seconds. Six domains improved and financial reports tied. Both prose-retention margins passed. A separate content screen found a one-answer financial-report deficit. Earlier checkpoints lost much of their advantage when Base received a longer output allowance. An installed everyday arithmetic test still favored Base. These results establish a development gain in completed answers. Whether training generalizes across independently fitted seeds and tasks remains open.

= Model and comparisons
The training set spans eight sources of supervision, including worked solutions, document-grounded and conversational questions, written requests, tables and free prose. The first fit consumed 768 examples over 384 two-example AdamW updates and 280.52 synchronized optimization seconds. We initialized the 0.8B hybrid directly from pinned upstream Base. Rank-16 adapters on its last twelve layers and a learned residual gate on a second visit to its twentieth layer supplied 4,669,441 trainable parameters. The repeated attention visit has independent history. Comparisons with untouched Base measure whole-model effects. We compare the int4 deployment with BF16 untouched Base on identical thinking-enabled prompt IDs, greedy stops and domain-specific token budgets. Thirty-two distinct source groups supply each domain. Interval estimates resample pairs within domain.

#figure(image("development-768.pdf",width:89%),caption:[Exact-delivery differences with paired 95% intervals and a post hoc lexical content screen. The two quantization levels and differing answer lengths both enter the service comparison.])

= Why the strict score overstates the gain
A label-hidden automated review of all 64 visible reading answers found a supported answer in 32/32 student and 26/32 Base outputs, compared with 27/32 and 0/32 on strict delivery. Five correct Base answers were truncated after the correct proposition. One further Base response correctly named the person but gave an incorrect account of a hearing. Both models offered “the Great Plains,” which the passage explicitly supports although the references specify the Midwest or northern region. The automated review uses one adjudicator and covers one development family.

= Retention and compute
Over 32 continuation windows from eight held-out books, mean loss rose from 3.066 to 3.252 nats/token. Over 108 windows from 27 documentation chapters, it rose from 1.699 to 1.845. Both exceed the 0.10 margin. The deployments processed the same 55,163 prompt tokens. They emitted 67,752 and 18,286 non-stop tokens, respectively. Prefill took 23.4 and 24.7 seconds. The decoder took 254.2 and 69.0 seconds. Counting all decoder tokens including stops, aggregate throughput was 266.7 and 267.9 tokens/s. The workload speed difference chiefly reflects how much text each model generated. It leaves speed at matched batch occupancy, precision and answer length unresolved.

The registered rule requires a ten-point macro gain, a paired lower bound above five points, four improving families and no loss above three points in any family. Independent fits, transfer, retention and longer-budget content checks govern the broad claim.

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
Values are nats per reference token. Across the same 140 windows, changing the student from four to eight bits reduced loss by 0.134 on books and 0.110 on documentation. Changing untouched Base from BF16 to four bits alone was sufficient to exceed the 0.10 degradation margin in both collections. At eight bits the distilled student's respective penalties were 0.027 and 0.036. This identifies deployment precision as a material cause of the initial retention failure. The same 1,024-update weights subsequently scored 86/224 at eight bits, including 8/32 in school mathematics and 14/32 in instruction following. Financial reports stayed at 0/32. Generation took 129.67 seconds.

#pagebreak()
= Training exposure and serving precision
At 4,096 distillation updates the student had seen 512 examples in each of eight families. Across 225,449 supervised positions, 183,994 also had a teacher distribution. Generating those distributions consumed 378.75 seconds and 47.70 MB. The student used 1,083.82 cumulative optimizer seconds after its 3,072-example parent. Two live optimizer generations, at 3,968 and 4,096 updates, were independently restored and verified. The learned residual multiplier on the additional layer visit was 0.0030.

#figure(image("training-trajectory.pdf",width:97%),caption:[Completed exact answers out of 32 per domain. Color gives the change from Base. Within each distillation horizon, paired int4 and int8 columns use identical trained weights. The final two columns continue preference training at a fixed deployment precision.])

Four-bit serving produced 66/224 exact deliveries in 124.92 seconds. At eight bits, 30 requests changed from incorrect to correct and 19 moved in the opposite direction. The resulting 77/224 took 146.60 seconds. The paired precision effect was 4.91 points (95% interval −1.34 to 10.71). Across the same 224 items, the eight-bit advantage over BF16 Base was 25.89 points (20.08 to 31.70). Screening the visible delivery for the reference reduced this to 16.52 points (10.27 to 22.32). Eight-bit prose losses increased by 0.020 nats/token on books and 0.042 on documentation. On the independent, 50-item ARC-Challenge likelihood panel the student scored 20 versus 25 for Base, rescuing one answer and spoiling six.

= What survives outside a benchmark prompt
The installed wheel answered three original everyday requests in fresh processes using the eight-bit release. It gave the correct revised date and room for a meeting and accurately noted the absence of a repair date. Given a 90-minute room booking, 12 minutes for setup, 18 minutes for cleanup and four speakers, it computed the available time as 54 minutes and delivered 13.5 minutes per speaker. Direct calculation gives 60 minutes available and 15 minutes each. Exact report accuracy remained 2/32 against 3/32 for Base, just outside the registered domain-loss margin. This release remains developmental. Learning to close more answers and preserving ordinary continuation loss did not establish reliable numerical reasoning.

#pagebreak()
= Can earlier delivery rescue a stalled answer?
We replayed each selected prompt with its own generated prefix. A post-hoc signal fired before the end of reasoning when the last eight tokens had appeared three times in the latest 64. A natural branch continued greedily. The intervention inserted the native end-of-thought delimiter and continued within the same original token budget. Neither branch received the answer or a reference passage. Later generated tokens could change on rebuilding the prefix, so the paired natural branch controls for replay.

#align(center)[#table(columns:(auto,auto,auto,auto,auto),
table.header([Decoder],[Flagged],[Rescues / spoils],[Capped before / after],[Suffix tokens before / after]),
[Untouched Base],[20],[2 / 0],[19 / 16],[4,100 / 3,759],
[Distilled int8],[28],[2 / 2],[23 / 15],[5,683 / 4,404])]

In the trained decoder ending thought early recovered a science and a deduction answer. It also turned a correct uncertain judgment into false and lost a correct arithmetic answer of 43,200. The natural branch regenerated the exact original sequence on 26/28 student and 12/20 Base cases. The two branches took 20.66 and 15.43 seconds on the selected student prefixes, and 25.45 and 25.16 seconds on Base. These measured replay times include prefix recomputation. A shorter tail did not increase the student's net exact score.

= Checking what a strict instruction score certifies
The two apparent Base rescues both passed the published instruction checker. One response simply repeated the request for a limerick and supplied no poem. We therefore inspected each of the 21 original completed instruction passes from the main comparison. A single automated reviewer read anonymously ordered prompts and responses before unmasking model identities. Seven of 11 student passes and four of ten Base passes had a clear omission, contradicted requirement, or factual error. The strict scorer checked bullet count on a request for three dog names. Both models supplied three bullets and only two distinct names. On another request the tester validated the title format and never assessed the explicit lowercase requirement. Some unflagged outputs still contained unverified claims. These review judgments preserve the original scores and are insufficient to establish a preference win.

= Isolating the repeated layer
At identical trained weights and eight-bit precision, physically removing the second visit reduced exact delivery from 77 to 69 of 224. The extra visit rescued nine answers and spoiled one. The paired gain was 3.57 percentage points (95% interval 0.89 to 6.25). Commonsense gained three, school math two, science two and instruction following one. The calculation uses a single development cohort and training seed. The full and single-visit models took 146.60 and 145.49 seconds. The marginal visit increased correctly delivered jobs per minute from 28.46 to 31.51.

#pagebreak()
= Giving each model 1,024 tokens
#figure(image("reasoning-allowance.pdf",width:100%),caption:[Effects of increasing both models’ output allowance on 32 source groups per domain. Each point compares the same student and Base deployments. A higher value favors the student.])
On the same 224 prompts, Base rose from 19 to 56 exact completions while the student stayed at 77. The longer allowance reduced the net advantage to 9.38 percentage points (95% interval 1.79 to 16.52; 52 rescues and 31 spoils). The student took 235.76 seconds and Base took 447.34. The content screen now favored Base, 104 to 90, with a student difference of −6.25 points (−13.39 to 0.45). Base solved ten school-math problems to the student's five. Thus output format and the initial time at which generation was stopped explain a substantial part of the original result. Independent fits will test whether the remaining effects replicate.

Holding the long-run tokens fixed and changing only the cutoff rescued 37 Base deliveries and spoiled zero. The same intervention changed zero student correctness decisions. The original short runs reproduced 169/224 Base prefixes and 220/224 student prefixes exactly. Three Base rescues and three spoils separated its original short run from its truncated long run. The difference between the two independently batched runs therefore cannot account for the aggregate improvement.

A separate blind review of all 64 long-allowance reading answers found a supported answer in 28/32 cases for each model. The student rescued two and spoiled two (paired 95% interval −12.5 to 12.5 points). Base incorrectly named Gwendolen’s mother as the speaker and counted four counties in a passage that said five. The student answered those questions but produced no visible answer about an injured boy or the name of a fish. The longer model answers were sometimes correct in prose yet had low word overlap with the short references. On these same stories the official CoQA scoring code yielded 65.52 student F1 and 23.68 Base F1. These are subset scores. The independent content judgments use one automated reviewer and do not resolve a small true difference between models.

#pagebreak()
= Training on preferences and verified mistakes
Of 512 new training-only student responses from four families, verification accepted 234 correct proposals and 192 mistakes. Another 86 had uncertain or unfinished deliveries. Starting at the 4,096-update distilled weights, 512 native updates combined 256 public pairs, 128 mined proposals and 128 rehearsal examples in 229.86 optimizer seconds. The frozen reference scores took 69.52 seconds. The updated model delivered 89/224 in 142.56 seconds against its parent’s 77 in 146.60. It rescued 28 and spoiled 16 (5.36 points, paired interval −0.45 to 11.16). Its content screen increased from 90 to 107 and improved in every family (7.59 points, 2.23 to 12.95). The student passed both prose margins but lost one strict instruction-following answer and six closed-book ARC answers to Base. Its held-out length-normalized preference accuracy rose only from 166 to 168 of 256. All results use one fitting seed.


At the long allowance the preference learner completed the same 89 requests exactly in 202.33 seconds. Its content screen rose relative to the parent, reaching 106/224 versus 104/224 for Base (difference 0.89 points, −5.36 to 7.14). A single automated reviewer compared anonymous responses to all 32 writing requests at the original allowance, preferring each model five times. Ten pairs had two central failures, one pair was equivalent, and eleven were unresolved. An installed test illustrated an operand-selection error. With 90 minutes booked, 12 for setup, 18 for cleanup and four speakers, it divided 30 by four and delivered 7.5. The supported answer is 15. These outcomes warrant separating likelihood of a preferred answer, formal compliance and task utility.

Stock Base at eight bits preserved all 50 BF16 ARC correctness decisions. The preference learner at the same precision rescued one and spoiled seven. Replacing the original character normalization with per-token normalization gave 23/50 against 26/50. Summing log likelihoods gave 17/50 against 22/50. The decrease appears across all three scoring conventions.

#pagebreak()
= Preference exposure and the cost of a correct answer
Continuing the same preference fit to 2,048 updates raised exact delivery from 89 to 97 of 224, while batch time fell from 142.56 to 131.99 seconds. Against the original distilled parent this was 33 rescues and 13 spoils, or 8.93 points (95% paired interval 3.13 to 14.73). The longer fit received 1,024 public pairs, 512 mined exposures and 512 rehearsal examples. Preference-stage optimization used 947.55 seconds and frozen-reference evaluation another 287.28. Both most recent optimizer generations restored in independent processes.

Against untouched Base, the student rescued 84 exact answers and spoiled six. It delivered 44.09 correct answers per minute against 4.07. Six family scores improved and financial reports tied. Books and documentation had loss penalties of 0.033 and 0.052 nats/token. The separate content screen counted 111 student and 53 Base passes (25.89 points, 20.09 to 31.70), including three and four financial reports respectively. A one-answer loss on 32 sources exceeds the three-point tolerance. ARC discrimination remained lower at 21/50 against 25/50 for Base. The development quality and service criteria for exact delivery pass, and the substantive-content criterion remains unmet.

= What changes when the learned update is smaller?
A prespecified inference intervention halved all LoRA output factors and the activated residual gate at the earlier 512-update release, before eight-bit fusion and rounding. Relative to full strength, ARC improved from 19 to 23 of 50, with five rescues and one spoil. The other four 50-item discrimination panels together gained one answer. Books and documentation loss decreased by 0.025 and 0.033 nats/token. Exact generation fell from 89 to 84 of 224 and visible-content passes from 107 to 106. Workload time fell by 14.35 seconds. School math gained five exact answers while deduction lost six. The single multiplier recovers some factual discrimination within the specified aggregate utility tolerance, with consequential family-level tradeoffs.

An original room-booking request asked four speakers to divide the time left after 12 minutes of setup and 18 minutes of cleanup in a 90-minute booking. In clean installed processes Base delivered the supported 15 minutes, the 512-update student gave 7.5, the half-strength variant gave 16.5 and the 2,048-update release gave 30. Its visible reasoning added both overheads to the booking. All four arms delivered the correct changed date and room on a separate request. The arithmetic counterexample persists as aggregate delivery improves.

On the 32 writing requests the instruction checker favored the 2,048-update model 13 to 10. A separate model-anonymous comparison favored it on six and Base on seven, with nine dual failures, nine unresolved pairs and one identical answer. One automated reviewer familiar with earlier Base outputs made these judgments. On a resignation request the student asked the employer to keep it in the job. Base delivered the resignation while missing the required echo. Formal compliance moved without a corresponding advantage in this review.
