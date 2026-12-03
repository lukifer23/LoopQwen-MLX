# Procedure campaign data sources

The generated dials, workshop rules, synthetic publications, Git repositories, SQLite sessions and work orders are constructed research examples. Make and Tar interventions alter local copies of real GNU manual source. The original documents, their notices and the amendment instructions are identified by the manual runner. [Manual sources and edition instructions](../../scripts/middle_depth_manuals.py)

| Material | Campaign use and modification | Publisher and terms |
|---|---|---|
| PG-19 | 80 distinct training windows from 64 books and eight held-out test books from the existing source-balanced corpus, tokenized short continuations | DeepMind and Project Gutenberg, books published before 1919, PG-19 release under Apache 2.0. [Dataset and citation](https://github.com/google-deepmind/pg19) |
| GSM8K | 80 public training questions with extracted numeric targets, first eight test questions in the reduced accuracy panel | OpenAI and Cobbe et al., MIT. [Dataset](https://huggingface.co/datasets/openai/gsm8k) · [Included notice](GSM8K-LICENSE.txt) |
| ARC-Challenge | Sixteen registered answer-choice requests. The new result files store keys and choice scores. | Allen Institute for AI, CC BY-SA 4.0. [Dataset](https://huggingface.co/datasets/allenai/ai2_arc) |
| WinoGrande | Sixteen registered answer-choice requests. The new result files store keys and choice scores. | Allen Institute for AI, dataset under CC BY. [Dataset and license distinction](https://github.com/allenai/winogrande#license) |
| SciQ | Sixteen registered answer-choice requests used for research evaluation. The new result files store keys and scores. | Johannes Welbl, Nelson F. Liu and Matt Gardner, CC BY-NC 3.0. [Dataset](https://huggingface.co/datasets/allenai/sciq) |
| HotpotQA | Eight validation bridge questions, short-answer grading, annotated support, BM25 and constructed evidence removal | Zhilin Yang et al., original dataset and Wikipedia passage notices. [Source notice](HOTPOTQA-NOTICE.txt) |
| LongMemEval | Four short-answer update items and four abstention items from the released oracle sessions, altered prompts and grading | Di Wu et al., MIT. [Authors’ cleaned dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) · [Included notice](LONGMEMEVAL-LICENSE.txt) |

The public panels reuse the registered project request ordering. Reduced denominators, truncation, output caps and extraction choices appear with the measurements. The experiments release scores under their actual protocol. [Panel specification](../diagnostics/procedure/panel-design.md) · [LongMemEval file and selection](../diagnostics/procedure/longmem.json)
