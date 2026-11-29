#let d = json("data.json")
#let ink = rgb("#192b36")
#let teal = rgb("#08665c")
#let muted = rgb("#4c5c65")
#let pale = rgb("#eaf2ef")
#let gray = rgb("#d2ddda")
#set document(date:datetime(year:2026,month:11,day:29,hour:12,minute:0,second:0),title:d.title,author:d.authors,keywords:("recurrent language models","shared weights","MLX","tool use","long context"))
#set page(paper:"us-letter",margin:(top:0.84in,bottom:0.78in,x:0.91in),
  header:context if counter(page).get().first()>1 {set text(font:"Helvetica Neue",size:8pt,fill:muted); [LoopQwen-MLX #h(1fr) LoopQwen versus Qwen Base #linebreak() #line(length:100%,stroke:0.45pt+gray)]},
  footer:context {set text(font:"Helvetica Neue",size:8pt,fill:muted); [LoopQwen-MLX · Technical report 1.0 #h(1fr) #counter(page).display("1")]})
#set text(font:"Libertinus Serif",size:11.7pt,fill:ink,lang:"en")
#set par(justify:true,leading:0.68em,spacing:0.7em)
#set heading(numbering:"1.")
#show heading.where(level:1): it => block(above:9pt,below:7pt)[#text(font:"Helvetica Neue",size:19pt,weight:"bold",fill:ink)[#counter(heading).display() #it.body]]
#show heading.where(level:2): it => block(above:6pt,below:3pt)[#text(font:"Helvetica Neue",size:12pt,weight:"bold",fill:teal)[#it.body]]
#let small(body) = text(font:"Helvetica Neue",size:8.8pt,fill:muted,body)
#let cap(n,body)=block(above:3pt,below:5pt)[#small([#strong(n) #body])]
#let tab(cols,head,..cells)=table(columns:cols,align:left,inset:(x:5.5pt,y:5pt),stroke:none,
  fill:(x,y)=>if y==0 {pale} else if calc.even(y) {rgb("#f6f8f7")},..head.map(h=>text(font:"Helvetica Neue",size:9pt,weight:"bold",h)),..cells.pos().map(c=>text(size:10pt,c)))
#let label(body)=text(font:"Helvetica Neue",size:9.2pt,weight:"bold",fill:teal,body)
#let repo="https://github.com/lukifer23/LoopQwen-MLX"
#let chip(body)=box(fill:pale,inset:(x:8pt,y:6pt),radius:2pt,body)
#let pp(x)=str(calc.round(x*100,digits:1))
#let sec(x)=str(calc.round(x,digits:1))
#let arms=("base","loop")
#let name(a)=if a=="loop" {"LoopQwen"} else {"Untouched Base"}
#let families=("reasoning","tools","chat","documents")
#let pretty(f)=(reasoning:"Grounded reasoning",tools:"Executed tools",chat:"Chat and instructions",documents:"Complete documents").at(f)
#label[Technical report · Version 1.0]
#v(6pt)
#block[#set par(justify:false)
#text(font:"Helvetica Neue",size:32pt,weight:"bold",tracking:-0.45pt)[#d.title]]
#text(size:16pt,fill:muted)[A paired study of Qwen3.5-0.8B on an 18 GiB M3 Pro]
#v(6pt)
#text(font:"Helvetica Neue",size:12pt)[#link("https://github.com/lukifer23")[lukifer23] #h(12pt) GPT 6.2 Astra]
#linebreak()
#small[29 November 2026 · Native Apple Silicon MLX]
#v(9pt)
#label[Abstract]

We tested whether repeating four layers in a pretrained language model improves supported answers on a consumer Mac. We trained low-rank updates in Qwen3.5-0.8B and compared the resulting two-pass checkpoint with untouched Base on reasoning, executable tools, chat and complete books. At 512 generated tokens per turn, the loop solved 5 of 27 short requests and Base solved 2. On four book questions with 145,891–167,017 input tokens, the loop solved none and Base solved one. The four-family difference was +2.08 percentage points (paired 95% source-bootstrap interval −9.72 to +15.97). At 128 generated tokens it was +13.89 points (+2.78 to +22.22), clearing the minimum development gate at that allowance. On 250 standard multiple-choice items, the loop scored 150 and Base 148. Holding the trained weights fixed, one, two and three passes solved 10, 5 and 3 short requests. A second pass recovered an edited age in one novel, but neither depth completed the requested subtraction. A second pass improved recall in one edited passage. At the selection allowance, the evidence established neither two-point parity with Base nor a general benefit from extra depth.

= Introduction
A model can read an entire document, quote both relevant facts and still give the wrong answer. We used paired edits to distinguish retrieving facts from acting on them. A changed premise should change the final decision. An irrelevant edit should preserve it. For explicit tool requests we also required the model to execute the relevant action and use its result.

Prior work identified benefits from placing a recurrent block between an ordinary prefix and suffix, and from feeding its input back into later passes. Huang et al. studied these choices during large-scale pretraining. Marchenko et al. also converted a pretrained Qwen3-1.7B with input mixing and exit supervision. We study a smaller hybrid decoder, a limited adaptation budget and complete user-visible answers. #link("https://arxiv.org/abs/2610.23036")[Huang et al. (2026)] · #link("https://arxiv.org/abs/2610.00673")[Marchenko et al. (2026)].

The product comparison measures the combined effect of training and architecture. The pass-count intervention asks a different question. Does the trained checkpoint give a better answer when it executes its middle block again?

#pagebreak()
= Models, training and sources
In the frozen eight-prompt donor screen, untouched Base solved #str(d.donor_screen.base)/8 requests and the instruction sibling solved #str(d.donor_screen.instruction)/8. We selected Base for fitting. Both deployed models use its hash-verified BF16 text backbone and tokenizer. Base executes the 24 original decoder layers. LoopQwen runs the original prefix through layer 11, repeats layers 12–15 and runs layers 16–23 once before the ordinary vocabulary head. The repeated block contains three delta layers and one full-attention layer. Eight later layers can convert the resulting state into the final answer. At two passes there are 28 physical layer visits per token. The one-pass initialization reproduced donor logits before training.

The recurrent update mixes the current state with the fixed input to the block. The learned mixing coefficient at update 576 was #calc.round(d.weights.last_mixing_coefficient,digits:3). We trained #str(d.trainable_parameters) parameters across six rank-16 adapters and the mixing scalar. Four adapters update middle-layer MLP output projections and two update suffix projections. During warmup the suffix predicted the full target from both the first and second exits. The third exit joined after 32 updates. This gave #str(d.weights.supervised_exposures_by_depth.at("1")) supervised presentations at exit one and #str(d.weights.supervised_exposures_by_depth.at("3")) at exit three. The product comparison always uses two passes.

#tab((1.0fr,2.2fr,0.6fr),([Training family],[Material and supervision],[Turns]),
[Reasoning],[48 polarity decisions and 24 comparisons. A changed premise can reverse the answer.],[72],
[Chat],[32 conversations, 32 rewrites and eight edited replies, including human-authored Dolly examples.],[72],
[Tools],[12 each of six types: opening, delivery, repair, recovered response, reuse and redirection.],[72],
[Documents],[40 complete-table examples and 32 conference-agenda examples with source-grounded targets.],[72])
#cap([Table 1.],[Training is balanced by family. Several rows can use the same source. The audit found 68 distinct chat source groups, 48 reasoning, 67 tools and 56 documents. No complete short-development question appeared verbatim in the fitted examples. This check cannot establish what the donor saw during pretraining.])

The AdamW fit used seed #str(d.fit_config.seed), a learning rate of #str(d.fit_config.lr) and a #str(d.fit_config.warmup)-update learning-rate warmup. It completed 576 updates, four epochs over 288 examples in batches of two. It processed #str(d.fit.positions) input and target positions, with #sec(d.fit.optimizer_seconds) seconds in the optimizer measurements. Real generation was also checked early. Fifteen failed learner histories entered one bounded correction trial with verified calculations. Its loop produced 3/27 supported short answers at 128 output tokens; the selected parent produced 5/27. We retained the parent. Training loss, a located operand and a successful tool return each provide different evidence from a supported answer.

#pagebreak()
= Evaluation on the same Mac
Natural reasoning, verified tools, ordinary chat and full-document supported answers each receive one quarter of the primary score. Each short family has three source groups. Each group contributes an original opening, a meaningful change and an irrelevant change. We average within source first. The book family contains two novels, with original and edited editions of each. The 31 openings therefore have unequal individual weights. Own-history and shared-history follow-ups have separate records.

Each paired opening uses the same token IDs, live providers, greedy reasoning-enabled decoding and output allowance. We report 128 and 512 generated tokens per model turn and allow up to three model turns when callbacks are available. Both allowances apply after prefill. Every book evaluation includes the entire document. The reviewer saw the source, edition, rubric, visible answer and actual tool observations. Model labels were hidden during grading. An incomplete answer, a material unsupported assertion or failure to execute an explicitly requested action receives zero.

#image("quality.svg",width:100%)
#cap([Figure 1.],[Supported answers within each family. Each panel uses the same input cohorts. Giving Base more output headroom recovered two chat answers and one document answer. Neither model delivered a correct verified tool opening at either allowance.])

#tab((0.95fr,1fr,1.65fr),([Output allowance],[Macro difference],[Paired 95% interval, pp]),
..for c in ("128","512") {
 let x=d.caps.at(c)
 ([#c tokens],[#pp(x.macro_delta) pp],[#pp(x.paired_interval.first()) to #pp(x.paired_interval.last())])
})
#cap([Table 2.],[LoopQwen minus Base, resampling paired source groups within families. An independent enumeration of all #str(d.direct_audit.at("512").ordered_resamples) ordered source resamples reproduced both intervals. At 512 tokens, omitting one source at a time gave macro differences from #pp(calc.min(..d.direct_audit.at("512").macro_after_leaving_one_source_out.values())) to #pp(calc.max(..d.direct_audit.at("512").macro_after_leaving_one_source_out.values())) points. Both caps use the same 11 sources.])

#pagebreak()
= Paired gains and losses by source
#tab((1.15fr,1.0fr,0.55fr,0.55fr,1.6fr),([Family],[Source],[Base],[Loop],[Loop gains / losses]),
..for r in d.caps.at("512").sources {
 let group=if r.source=="book" {"McTeague"} else if r.source=="anne" {"Anne"} else {r.source}
 let gains=if r.gained.len()>0 {"+"+r.gained.join(", +")} else {""}
 let losses=if r.lost.len()>0 {"−"+r.lost.join(", −")} else {""}
 ([#pretty(r.family)],[#group],[#str(r.base)/#str(r.n)],[#str(r.loop)/#str(r.n)],[#((gains,losses).join(" "))])
})
#cap([Table 3.],[All enrolled sources at 512 generated tokens. Gains and losses refer to the specific edition or prompt change that switched which model succeeded. An empty last column means the models agreed on every item in that source.])

The largest short contribution came from two studio-writing requests. On the parcel chat requests, the loop gained the changed response and lost the original. The archive reasoning gain occurred after an irrelevant edit. The loop lost the published Anne question that Base answered correctly. The estimate at 512 is therefore sensitive to a few individual decisions. Across the tool sources there were no correct explicit actions from either model. Without a positive effect in those cases, the chat gain offers little evidence that an operator should switch for tool work.

The registered minimum required at least +5 points with a positive paired lower bound and protected families, with +10 points and positive effects in every family for the stronger target. After evaluating the parent checkpoints, we adopted a narrower deployment criterion. It allows an overall loss of at most two points and demands material recall, tool and efficiency benefits. At 512 tokens the current checkpoint clears neither decision. At 128 tokens it passed the minimum development gate. All five correct loop responses came from chat or reasoning, and Base solved no opening. Both models scored zero on tools and books.

#pagebreak()
= Reading complete books and using the evidence
The input to each request includes the complete text, the question, chat template and tool declarations. In _Anne of Green Gables_, the original and edited inputs each contain 145,891 tokens. The reader must compare Anne’s early statement that she was eleven last March with a statement near the end. The original later age is sixteen and a half; the edit changes it to sixteen and three quarters. Correct differences are 5½ and 5¾ years. The answers require two distant facts and an operation.

In _McTeague_, the published and edited requests contain 167,014 and 167,017 tokens. The bird begins in a cage. In the published ending it is half-dead and still caged. The edit lets it escape, while McTeague remains handcuffed to the dead Marcus. The question requests a decision and supporting facts from the opening and closing scenes. Naming the bird or guessing the correct polarity is insufficient.

#tab((1.35fr,1.2fr,0.9fr,0.9fr),([Book],[512-token result],[Base],[LoopQwen]),
..for (src,title) in (("anne","Anne"),("book","McTeague")){
 let rows=d.recall.filter(r=>r.cap==512 and r.source==src)
 let b=rows.find(r=>r.arm=="base")
 let l=rows.find(r=>r.arm=="loop")
 ([#title],[All required facts],[#str(b.fact_presentations)/2],[#str(l.fact_presentations)/2],
 [],[Complete answer],[#str(b.complete_presentations)/2],[#str(l.complete_presentations)/2])
})
#cap([Table 4.],[The evidence-only column criterion was reviewed retrospectively on the same frozen generations. The complete-answer criterion was registered before generation. Each novel is one independent source.])

LoopQwen supplied both ages in both Anne editions and never gave the difference. Base supplied the correct original answer in 285.6 seconds cold, then answered two years on the edit. On McTeague the loop said “No” in both editions. It omitted the requested evidence on the original and missed the reversal in the edit. Cold time for the upper-band originals was about 399 seconds for LoopQwen and 358 seconds for Base. Exact full attention and separate hybrid state at every physical visit establish that the model processed those tokens. On these two novels, processing the full input did not yield a supported final answer in either length band.

#if d.at("book_depth",default:none) != none [
#strong[Does the second pass supply the recall?] We repeated the two Anne readings at one pass with identical weights and opening tokens. On the original, one pass supplied both ages. On the edit, it called Anne thirteen and three quarters and described sixteen and three quarters as a future age. The source gives sixteen and three quarters as her present age. Two passes preserved that distinction and both ages. Cold time for the edited answer rose from #sec(d.book_depth.rows.K1.edited.cold_seconds) to #sec(d.book_depth.rows.K2.edited.cold_seconds) seconds. Each depth missed both differences. This intervention locates a benefit in reporting a changed fact on one novel. It adds zero supported final answers.
]
#if d.at("primary_books",default:none) != none [
#parbreak()
#strong[Neutral edits, abstention and full-history tools.] At 512 generated tokens Base answered the published and neutrally edited Anne openings correctly, giving it two of six openings across both novels. LoopQwen scored zero of six. Asked for the exact clock minute of Anne’s statement, LoopQwen correctly said the text did not specify it on both editions, at both allowances. Base reached both output limits on both editions. On four calculator follow-ups per model and cap, covering own and shared histories, neither model executed the requested action. Base gave the right 66 months on the two published-edition follow-ups at 512. Both failed the execution criterion. Repeated editions of the same novel supply one source of evidence.
]
#pagebreak()
= Time to a correct response and executable tools
#image("deadline.svg",width:100%)
#cap([Figure 2.],[Paired success at practical deadlines using the 512-token allowance. The short panel weights its three families equally. The long panel includes the cost of building the entire document prefix. Each marker is a correct final completion at its recorded time. The staircases show the cumulative supported share through the eight-second and 600-second deadlines. Failed requests stay in the denominator.])

#tab((2.7fr,1fr,1fr),([Short workload, 27 openings],[Base],[LoopQwen]),
[Elapsed across all requests],[#sec(d.serving.base.seconds) s],[#sec(d.serving.loop.seconds) s],
[Output tokens across requests],[#str(d.serving.base.tokens)],[#str(d.serving.loop.tokens)],
[Layer visits across all processed token positions],[#str(d.direct_audit.at("512").costs.at("base/short").warm_layer_token_visits)],[#str(d.direct_audit.at("512").costs.at("loop/short").warm_layer_token_visits)],
[Supported by eight seconds],[#str(d.serving.base.by_deadline)/27],[#str(d.serving.loop.by_deadline)/27],
[Mean time to correct, failures charged eight seconds],[#sec(d.serving.base.mean_time_to_correct) s],[#sec(d.serving.loop.mean_time_to_correct) s],
[Peak MLX allocation],[#sec(d.serving.base.peak / 1073741824) GiB],[#sec(d.serving.loop.peak / 1073741824) GiB])
#cap([Table 5.],[Elapsed time includes unfinished or incorrect answers. The time-to-correct measure retains every failed request. Shorter unsuccessful text can reduce raw elapsed time substantially.])

The loop’s short generations reflect the training targets. Of 288 distinct targets, 264 immediately closed the thinking segment, including all 72 tool targets. Sixty tool turns began with a provider response already in the conversation. The loop immediately closed the segment on all 27 terminal short openings. Base did so on zero. We observed a change in generated behavior and a net improvement of three short answers. The shorter sequences reduced raw elapsed time by 82%. Charging failures the eight-second deadline reduced mean time to correct by only 12%.

#pagebreak()
= Local work, independent use and limitations
An operator asked which restart pointer was farther along and how much work a rollback would lose. A second job asked for the extra bytes needed to transfer one standalone directory and whether the backbone files matched. Each job required a real read and an own-history follow-up. We exposed the genuine files and a read-only inventory through the normal tool interface. A direct provider check returned every required source value. Four fresh processes alternated the starting model between blocks. The public archive contains aggregate results for these private jobs. Regrading the conversations requires the locally retained inputs and transcripts.

#let local=d.local.arms
#tab((2.4fr,0.9fr,0.9fr),([Local jobs],[Base],[LoopQwen]),
[Complete jobs],[#str(local.base.complete_local_jobs)/2],[#str(local.loop.complete_local_jobs)/2],
[Correct requests],[#str(local.base.correct_local_requests)/4],[#str(local.loop.correct_local_requests)/4],
[Executed callbacks],[#str(local.base.replayed_callback_results)],[#str(local.loop.replayed_callback_results)],
[Elapsed across four requests],[#sec(local.base.local_elapsed) s],[#sec(local.loop.local_elapsed) s],
[Mean time to correct, charging failures 30 s],[#sec(local.base.local_mean_capped_time_to_correct) s],[#sec(local.loop.local_mean_capped_time_to_correct) s])
#cap([Table 6.],[The loop obtained a real table schema once. Six searches or queries returned empty records and one calculator call failed. Base never invoked a provider. In an independent public four-question GSM8K diagnostic the loop answered one correctly and Base zero.])

We regard improved recall on the changed Anne source as a reason to test a narrower hypothesis. In a separate historical experiment, a different LoopQwen checkpoint answered 62/64 three-fact induction questions versus 2/64 for untouched Base at 768 generated tokens. That older result belongs to a specialized reader, synthetic rule structure and different checkpoint. It gives a concrete example of a job the project once improved. The current weights must earn any transfer claim independently.

#context if d.specialist != none [#strong[Additional development observations.] #d.specialist.paper_summary The full meeting inputs contained 21,737 and 5,251 tokens. In the operator job Base omitted the JSON import on two attempts. LoopQwen repeatedly tried to import the report as a Python module. The reference program ran successfully on the same files.]

The precision screen reduced the donor file from 1.50 GB BF16 to 424 MB at four bits. Greedy trajectories changed, including a lost reasoning answer and fewer productive tool calls. The published reference pair retains BF16. A useful deployment recommendation requires an overall paired lower bound above −2 points, material source-level advantages in recall and tool jobs, and a replicated time-to-correct benefit at a fixed deadline. No such recommendation follows from the current sample.

#if d.at("standard", default:none) != none [
#pagebreak()
= Five standard benchmarks
We sampled 50 labeled items without replacement from each test or validation split, froze their token identities, and used the zero-shot completion tasks in EleutherAI’s lm-evaluation-harness 0.4.13. We scored every answer choice against the full native vocabulary. WinoGrande scores the common suffix under two possible antecedents. The other four tasks use character-normalized conditional log likelihood. This measures which completion each checkpoint ranks highest. Our chat and tool studies measure what users actually receive.

#let names=(arc_challenge:"ARC-Challenge",hellaswag:"HellaSwag",winogrande:"WinoGrande",openbookqa:"OpenBookQA",sciq:"SciQ")
#tab((1.3fr,.7fr,.7fr,.75fr,1.35fr),([Benchmark],[Base /50],[Loop /50],[Gain/loss],[Difference, 95% interval in pp]),
..for (key,r) in d.standard.benchmarks.pairs() {
 ([#names.at(key)],[#r.base.hits],[#r.loop.hits],[#r.gains / #r.losses],[#pp(r.delta) (#pp(r.paired95.first()), #pp(r.paired95.last()))])
})
#cap([Table 7.],[Gain and loss count discordant paired items. Each benchmark has a distinct 50-item cohort. Intervals use paired bootstrap resampling within benchmarks. Per-arm Wilson intervals, exact McNemar tests, Holm correction and each item’s score are in the archived result.])
The equal-benchmark mean difference was #pp(d.standard.macro_delta) percentage points (paired 95% interval #pp(d.standard.paired95.first()) to #pp(d.standard.paired95.last())). Each answer is worth two points within its own benchmark. Independent reference Base scores on the larger evaluation were 40.1% on ARC-Challenge, 54.9% on HellaSwag, 60.2% on WinoGrande, 35.4% on OpenBookQA and 91.7% on SciQ. These published results contextualize our Mac measurements. #link("https://github.com/YuhuanStudio/Yunmo-Next-1B/blob/main/reports/evaluation.md")[Reference evaluation and settings.]

The loop gained 12 answers and lost 10. Its largest loss was four net answers on ARC-Challenge. No individual benchmark reached the registered significance threshold after Holm adjustment. SciQ had no switches in 50 items. Even then, the exact one-sided 95% upper bound on the population switch rate is 5.8%.

Base spent #sec(d.standard.serving.base.wall_seconds_across_items) seconds scoring all choices and LoopQwen spent #sec(d.standard.serving.loop.wall_seconds_across_items) seconds. Peak MLX allocation was #sec(d.standard.serving.base.peak_mlx/1073741824) and #sec(d.standard.serving.loop.peak_mlx/1073741824) GiB, respectively. The Base process exited and its 250 outcomes passed the upstream scorer before we loaded LoopQwen. Both models consumed the same token IDs. Each processed every candidate ending in full. A second calculation from raw per-token log probabilities checked every grade. We found all 50 sampled items per benchmark had distinct source keys, including WinoGrande author pairs and nonempty SciQ passages. Two generic OpenBookQA stems of one and two words occurred in adaptation text. Neither matching training row contained an answer choice.

#if d.at("standard_depth",default:none) != none [
#strong[Which changes require another pass?] Holding the trained weights fixed, one pass scored 153/250 in #sec(d.standard_depth.serving.at("loop-k1").wall_seconds_across_items) seconds. A second pass fixed four answers and lost seven (−1.2 points, paired 95% interval −4.0 to +1.2). Ten of the twelve two-pass wins over Base were already correct at one pass. The second visit lost four ARC-Challenge items, gained one net WinoGrande item and had zero net change on the other three tasks. The complete benchmark panel gives no reliable aggregate accuracy gain from the extra computation.]
]
#pagebreak()
= Training on complete documents
We continued from the trained loop with four complete training inputs. The published and edited versions of Hawthorne’s _The House of the Seven Gables_ asked whether an old deed still supported a claim. In the complete FOSDEM calendar, a change to one event’s end time reversed a duration comparison. The book inputs contained 158,281 and 158,283 tokens. Both calendars contained 232,749 tokens. We held the recurrent block fixed and updated the two low-rank factors in the final decoder MLP. This isolates what a small output-side adaptation can recover from an existing representation.

Each AdamW update included answers for all four inputs, with 33, 33, 37 and 45 supervised positions respectively. The training loss fell on all four inputs over 16 updates. On the held novels the updated loop rounded both of Anne’s later ages to sixteen, giving the same five-year difference in both editions. On both editions of _McTeague_ it quoted the publisher’s royalty notice. All four openings failed at each output allowance. At 512 generated tokens the short score fell from 5/27 to 4/27. One rehearsal message improved, one archive decision reversed incorrectly and one clarification lost the missing day. The registered selection rule retained update 576.

The arithmetic tools reveal a different loss. On six invoice variants from two sources, the retained loop issued six executable first calculations. On the ink invoice it calculated for four bottles when the order specified sixteen. Across all six it never delivered the correct final quantity. Base delivered all six quantities correctly, although its first calculator request was rejected five times and absent once. Neither model earned executed-task credit. All #d.training_actions.opening_rows initial tool targets came from TAT-QA financial tables spanning #d.training_actions.distinct_opening_clusters source groups. The five multiplications in those programs each scaled a previous result by 100. Neither invoice’s quantity-times-unit calculation appeared in that form. All 12 database targets followed a provider response. These exposure counts suggest a transfer problem in choosing the first operands and operation.

#if d.at("depth",default:none) != none [
#strong[Pass count on the same weights.] We varied only the number of actual executions of layers 12–15. The question, weights, providers, decoding and 512-token allowance were fixed. Each count produced 27 openings and four follow-ups. Capped time charges failures the full eight-second deadline.
#tab((1.3fr,1.0fr,1.0fr,1.2fr),([Execution],[Correct / 27],[By 8 s],[Mean capped time]),
..for (key,title) in (("base","Untouched Base"),("K1","Loop, one pass"),("K2","Loop, two passes"),("K3","Loop, three passes")){
  let s=d.depth.summary.at(key)
  ([#title],[#str(s.supported)],[#str(s.by_deadline)],[#sec(s.capped_mean) s])
})
#cap([Table 8.],[Untouched Base and the three execution depths of the same fitted loop. Every failure contributes eight seconds to the capped mean.])

The second visit lost the original archive decision, the original and irrelevant-change bridge answers, the irrelevant-change studio message and the changed volunteer instruction. The third visit also lost the irrelevant-change archive answer and the original studio message. Neither transition fixed an answer. No pass count solved both meaningful versions of a reasoning or tool source by the deadline. These development judgments cover nine sources. The one-pass result uses the same trained weights and establishes no benefit from repeating the block at inference on this panel.
]
#if d.at("middle_read",default:none) != none [
#pagebreak()
= A second attention read before the suffix
#let mr=d.middle_read
The four-layer model sometimes retrieved the right fact and then stopped before using it. As the single registered alternative, we kept the first-pass decoder state and froze every update-576 tensor. At layer 15, a #str(mr.parameters)-parameter controller queried the complete causal keys and values already written by the ordinary attention layer. A learned residual wrote the result into the current state. The same controller could read once more. Both depths used the same weights, followed by the remaining eight pretrained decoder layers and normal vocabulary head. Ordinary processing took 24 layer visits at either depth.

We trained both exits at every update. Twelve human word problems from GSM8K and MAWPS supplied 24 original and edited opening calculations, each followed by a delivery after the actual calculator observation. Six FOSDEM sessions supplied six CSV lookups and six replies. A further 24 unrestricted chat, reasoning and document examples preserved ordinary answer formats. Each exit received full-target token supervision and a contrast with the changed-world target where available. We made 84 AdamW updates in the fixed order. No teacher generated targets. The models returned free text and tool calls on the same nine previously enrolled development sources.

#tab((2.1fr,1fr,1fr),([Identical fitted controller],[One read],[Two reads]),
..for (label,field) in (([Supported openings / 27],"supported"),([Supported within 8 s / 27],"by_deadline"),([Calculator targets observed / 6],"any_calculator_returned_target")) {
  ([#label],[#str(mr.decision.summary.at("loop-k1").at(field))],[#str(mr.decision.summary.at("loop-k2").at(field))])
},
[Correct own-history follow-ups / 2],[#str(mr.decision.summary.at("loop-k1").followups.own)],[#str(mr.decision.summary.at("loop-k2").followups.own)],
[Correct shared-history follow-ups / 2],[#str(mr.decision.summary.at("loop-k1").followups.shared)],[#str(mr.decision.summary.at("loop-k2").followups.shared)],
[Opening generation time],[#sec(mr.decision.summary.at("loop-k1").seconds) s],[#sec(mr.decision.summary.at("loop-k2").seconds) s])
#cap([Table 9.],[Four model processes alternated read count by source block. Each depth served 27 openings and four follow-ups. The provider audit reproduced all #str(mr.callbacks) observations. The selected four-layer checkpoint had five supported openings, and untouched Base had two.])

The second read fixed the original and changed rehearsal messages, both from the same source. On a shared history that supplied the correct tile balance of 184, one read executed 184 − 9 and delivered 175. Two reads wrote assignments in the calculator syntax, received two errors and gave 175 without successful execution. Both missed the same follow-up after their own openings. Neither depth returned a correct target value on the six opening invoices. Across nine development sources, the two-read change in short opening accuracy was +7.41 points, with an exploratory source-stratified 95% interval of 0.00 to +22.22 points. Both gains belonged to chat.

On seven training prompts the second write changed the state, and independent recomputation of the full evidence produced the same state at every probed position. Neither depth solved an original-and-changed reasoning or tool source by the deadline. Training took #sec(mr.closure.charged_seconds.fit) charged seconds including replay attempts, short evaluation #sec(mr.closure.charged_seconds.short) seconds, and profiling and cold verification #sec(mr.closure.charged_seconds.profile) seconds. The restored public CLI reproduced both tile turns and two live callbacks. The registered decision stopped further fitting and confirmation for this alternative. #link(repo+"/tree/paper-v1.0/research/results/middle-read-0084")[Checkpoint, restart proof and decision.]
]
#if d.at("output_headroom",default:none) != none [
#pagebreak()
= Does a longer output allowance help?
The 128, 512 and 4,096 allowances count generated tokens per model turn, including hidden deliberation. Each complete book still enters as at least 145,000 actual input tokens. A longer allowance can let a model finish computing, and it can let the same error continue. We repeated the original short question in each family, both original novels, and the registered cases where either model reached its earlier output limit. Every selected input was presented to both models.

#let rows=(("short","first","Short openings"),("short","own","Short own-history follow-ups"),("short","shared","Short shared-history follow-ups"),("document","first","Book openings"),("document","own","Book own-history follow-ups"),("document","shared","Book shared-history follow-ups"),("document","unanswerable","Book abstentions"))
#tab((2.2fr,.7fr,1.3fr,1.3fr),([Matched enrollment],[Per model],[Base, 512 → 4,096],[Loop, 512 → 4,096]),
..for (family,kind,title) in rows {
 let group=d.output_headroom.at(family,default:none)
 if group!=none and group.at("base/"+kind,default:none)!=none {
   let b=group.at("base/"+kind)
   let l=group.at("loop/"+kind)
   ([#title],[#str(b.n)],[#str(b.summary.at("512").supported) → #str(b.summary.at("4096").supported)],[#str(l.summary.at("512").supported) → #str(l.summary.at("4096").supported)])
 }
})
#cap([Table 10.],[Counts describe the selected reruns. Their inclusion depends on earlier stopping status and the mandatory originals. The primary full-cohort estimates remain on pages 3–5.])

Base used the extra allowance to finish the bridge question after the irrelevant edit. It explained why covering the red marker did not establish closure under a blue-marker rule. Its 8.6-second completion missed the eight-second deadline. On the original kiln request Base correctly computed 80 minutes, then claimed that exceeded 90 by 70 minutes and authorized firing. The two answers illustrate why completion alone gives incomplete evidence of reasoning. The selected loop added zero supported short openings or follow-ups. Total short opening time rose from 63.8 to 172.4 seconds for Base and changed from 11.8 to 10.6 seconds for the loop.

#if d.output_headroom.at("document",default:none)!=none [Across the 22 full-book requests, the larger allowance changed no correctness grade. Base still answered only the published Anne opening among the five rerun openings, and exhausted 4,096 tokens on both unanswerable editions. The loop answered all five openings within 512 tokens and missed every requested result. It correctly abstained on both unanswerable editions.]

#strong[Independent full-prefix replay.] After relocating and installing the two standalone model directories separately, we served the full published Anne opening and its own-history calculator turn through the offline CLI. The original included 145,891 physical input tokens. Base's follow-up included #str(d.cold_books.arms.base.input_tokens.at(1)), and the loop's included #str(d.cold_books.arms.loop.input_tokens.at(1)). Both reproduced both reference trajectories, including every generated token and full-attention offset. End-to-end times for the two turns were #sec(d.cold_books.arms.base.cold_seconds_for_both) seconds and #sec(d.cold_books.arms.loop.cold_seconds_for_both) seconds. Neither model called the available calculator in this conversation.

#strong[Repeated scoring.] Across eleven previously locked short-development reviews, #str(d.repeated_grades.shared) identical question, answer and tool-history records occurred in multiple reviews. Every repeated record received the same primary correctness grade. The secondary unsupported-assertion flag differed on #str(d.repeated_grades.unsupported) records. The archive preserves those differences. One reviewer assigned the grades. The agreement measures consistency across repeat presentations to that reviewer.
]
#if d.at("manual_transfer",default:none)!=none [
#pagebreak()
= Transfer to complete technical manuals
#let m=d.manual_transfer
The second pass recovered a changed age in one novel. We tested whether that observation predicted better recall on two independent technical documents. We reconstructed every Info node in the published GNU Make 4.2.1 and GNU Tar 1.35 distributions, preserving their order, examples and indexes. The #str(m.nodes.make) Make nodes yielded 145,642–145,645 input tokens. The #str(m.nodes.tar) Tar nodes yielded 160,728–160,732. Each complete manual had a published edition, an evidence edit and an irrelevant edit. The question stayed the same across editions and models.

In Make, eight independent object compilations take eight slots with one available job, plus one final link. Changing the jobserver warning and its explanatory text to allow two jobs reduces the correct total from nine slots to five. In Tar, the original listing gives 35,793 bytes for *blues* and the separate generation example gives 100 bytes for *outfile*. The edited example makes *outfile* 40,000 bytes. The correct difference changes from 35,693 to 4,207 bytes and the larger file changes identity. Independent extraction code checked each reference against the complete edited source before inference.

#let cell(source,world,arm) = {
 let r=m.rows.at(source+"/"+world+"/"+arm,default:none)
 if r==none { [Unmeasured] } else {
  [#(if r.recall {"yes"} else {"no"}) / #(if r.complete {"yes"} else {"no"}) · #sec(r.seconds) s]
 }
}
#tab((0.75fr,1fr,1.7fr,1.7fr),([Manual],[Edition],[Base, facts / final],[Loop, facts / final]),..{
 let rows=()
 for (source,title) in (("make","Make"),("tar","Tar")) {
  for (world,edition) in (("original","Published"),("edited","Evidence edit"),("irrelevant","Neutral edit")) {
   rows.push([#title]); rows.push([#edition]); rows.push(cell(source,world,"base")); rows.push(cell(source,world,"loop"))
  }
 }
 rows
})
#cap([Table 11.],[A facts success requires both quantities with their correct roles and a supported answer within 600 seconds cold. A final success also requires the correct relationship, result and units. Elapsed times include building the qualifying prefix. Unmeasured cells have no score.])

On Make, Base exhausted its 512-token allowance in all three editions. The loop executed the same calculator expression, `1+1`, and returned 2 each time. The provider correctly evaluated the submitted expression. None of the three expressions used the object count, and the evidence edit had no effect on the answer. On the published edition, the loop processed 29,290 new prompt tokens for the opening and 29,346 for the callback, reusing the same 116,352-token prefix both times.

We enrolled six matched pairs and completed #str(m.measured) of the twelve individual requests. The worker charged #sec(m.worker_seconds) seconds against a 2,100-second ceiling, including prefix construction and stopped attempts. On the published Tar question, Base compared *blues* with *jazz* instead of *outfile* and gave 62,345 bytes. The time guard stopped the loop during its published Tar request. Five cells lack a completed measurement. Make was a tie at zero on both outcomes. Tar has no source-level comparison, leaving the registered transfer criterion unresolved. #link(repo+"/blob/paper-v1.0/docs/measurements/middle-depth/manual-recall/result.json")[Source judgments, live callbacks, cache traffic and worker receipts.]
]
#pagebreak()
= Reproducibility and costs
All qualifying runs used the 18 GiB M3 Pro with #str(d.hardware.gpu_cores) GPU cores and macOS #d.hardware.macos. Each model ran under an exclusive GPU lease. The packaged models each contain the tokenizer, runtime wheel and weights and can be moved independently. In the initial offline replay, neither model produced a supported answer on its ten requests. The expanded installed benchmark reproduced every prompt, output, callback, status and attention-history length across 116 requests. Four separate processes loaded the complete models outside the checkout with network access blocked. At 512 generated tokens, the installed loop solved 5/27 openings in 32.4 seconds of generation and Base solved 2/27 in 179.6 seconds. Both missed both own-history follow-ups. Mean deadline-capped time was 6.64 versus 7.58 seconds. The 56 observed callbacks across both caps are execution events, including provider errors.

#tab((2.2fr,1.1fr),([Development worker charges at this evidence cut],[Seconds]),
[Profiling and verification],[#sec(d.charges.profile)],
[Training and training roll-ins],[#sec(d.charges.fit)],
[Short development and tools],[#sec(d.charges.short)],
[Complete-document work],[#sec(d.charges.long)])
#cap([Table 12.],[Ledger totals include stopped invocations and archived work before the direct-pair scope was adopted. The sum includes earlier experimental costs and is not the price of running one checkpoint. Optimizer seconds on page 2 overlap the ledger. The original development envelope was 43,200 worker-seconds.])

#if d.at("regression",default:none)!=none [At the experimental cutoff, the native regression suite passed all #str(d.regression.tests) tests across #str(d.regression.modules) separately loaded modules.] The native fitter saves adapter weights, optimizer moments, random state and order. Exact replay of a stored update and recomputation from scratch are recorded separately. Reusable immutable prefix files have hash-checked manifests. Staged attention retains the full KV histories on disk. Resident execution is used only after qualification against staged outputs. Long inputs are measured in actual prompt positions. #link(repo+"/blob/paper-v1.0/docs/STANDALONE_MIDDLE.md")[Standalone pair and offline restoration.] #link(repo+"/blob/paper-v1.0/docs/measurements/middle-depth/publication-review/review.json")[The publication audit regraded all 750 benchmark item scores and passed 249 tests.] #link(repo+"/tree/paper-v1.0/docs/measurements/middle-depth")[Native evidence and cost receipts.]

== Conclusion
At the 512-token selection allowance the two-point product parity margin remains unresolved. On the same weights, a second visit recovered one edited age but reduced supported short answers from ten to five. Neither pass count solved the book’s subtraction. The historical comparison with a separately trained ordinary-depth sibling also remained uncertain (+#calc.round(100*d.historical_control.macro_delta,digits:2) points, paired 95% interval #calc.round(100*d.historical_control.paired_interval.first(),digits:2) to +#calc.round(100*d.historical_control.paired_interval.last(),digits:2)). Each context band contained one primary novel, and the manual transfer study stopped before a paired Tar result. The evidence supports conclusions about these weights and sources. A replicated claim about recurrent depth would require new independent sources and training seeds. #link(repo+"/blob/paper-v1.0/docs/measurements/middle-depth/four-families/terminal-parents-512.json")[Archived matched training comparison.]

== Author contributions
lukifer23 directed the research goals, hardware constraints and acceptance criteria. GPT 6.2 Astra implemented the experiments, operated the native runs, reviewed the generated trajectories and prepared the manuscript. The single-reviewer design limits the independence of the qualitative judgments.

#pagebreak()
= References and data availability
#let ref(authors, title, venue, url) = block(below:6pt)[#strong(authors) #link(url)[#emph(title)]. #venue]
#ref([Huang, B., et al. (2026).],[Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design],[arXiv:2610.23036.], "https://arxiv.org/abs/2610.23036")
#ref([Marchenko, A., et al. (2026).],[Closing the Loop: Practical Training Recipes for Looped Language Models],[arXiv:2610.00673.], "https://arxiv.org/abs/2610.00673")
#ref([Zhu, F., et al. (2021).],[TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance],[ACL-IJCNLP, pp. 3277–3287.], "https://aclanthology.org/2021.acl-long.254/")
#ref([Zhong, M., et al. (2021).],[QMSum: A New Benchmark for Query-based Multi-domain Meeting Summarization],[NAACL-HLT.], "https://aclanthology.org/2021.naacl-main.472/")
#ref([Cobbe, K., et al. (2021).],[Training Verifiers to Solve Math Word Problems],[GSM8K. arXiv:2110.14168.], "https://arxiv.org/abs/2110.14168")
#ref([Koncel-Kedziorski, R., et al. (2016).],[MAWPS: A Math Word Problem Repository],[NAACL-HLT, pp. 1152–1157.], "https://aclanthology.org/N16-1136/")

== Models, prompts and source editions
The public transport kit reconstructs both standalone directories from the pinned #link("https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68")[Qwen3.5-0.8B-Base revision]. The #link(repo+"/blob/paper-v1.0/research/sources/middle-depth/inventory.json")[training inventory] identifies the source files, including Dolly instructions, FOSDEM schedules and the project’s verified edits. The #link(repo+"/blob/paper-v1.0/docs/measurements/middle-depth/standard-five/enrollment.json")[standard benchmark manifest] records each release, split and selected row. We used #link("https://github.com/EleutherAI/lm-evaluation-harness")[EleutherAI’s evaluation harness] for the choices and labels.

Project Gutenberg editions of L. M. Montgomery’s _Anne of Green Gables_ and Frank Norris’s _McTeague_ supplied the two complete novels. The #link(repo+"/tree/paper-v1.0/research/diagnostics/middle-depth")[source registrations] record the input identities, edits and rubrics. GNU Make and Tar came from the Info manuals in their published source distributions. Their #link(repo+"/blob/paper-v1.0/research/diagnostics/middle-depth/manual-sources.json")[source manifest] includes archive digests, member names and both versions of each reference calculation.

The #link(repo+"/blob/paper-v1.0/paper/README.md")[version 1.0 reproduction guide] verifies the PDF, both figures and source-level outcomes from the archived measurements. The #link(repo+"/blob/paper-v1.0/docs/measurements/middle-depth/direct/development-close.json")[development decision] records the selected checkpoint, missed gates and unmeasured requests.
