# From financial statements to executable arithmetic

The input is a question and the available table cells and paragraphs of a report excerpt. The system ranks the facts, writes a short program, executes it and links its numeric literals back to the retrieved sources. The [worked example](example-output.json) traces a 25% increase to two cells in an [invented report](example.json). [Reproduce the study or run the CLI](REPRODUCE.md).

## Results on 500 held-out MultiHiertt contexts

| Source selection | Generator | Correct values | Equivalent formulas | Equivalent with unique annotated sources |
|---|---|---:|---:|---:|
| BM25, eight facts | Published FinQA adapter | 98 (19.6%) | 62 | 55 |
| Hybrid, eight facts | Published FinQA adapter | 116 (23.2%) | 80 | 71 |
| Hybrid, same eight facts | Additional supervised LoRA | **187 (37.4%)** | **158** | **139** |
| Annotated facts supplied | Published FinQA adapter | 235 (47.0%) | 192 | 190 |
| Annotated facts supplied | Additional supervised LoRA | **357 (71.4%)** | **306** | **291** |

All rows use the same 500 multi-step questions, with one question per context. The last two rows isolate program generation with annotated evidence. The first three rows include retrieval from the dataset's cell descriptions and paragraphs. No raw PDF extraction is involved.

- **Overall gain.** The full system recovered 111 answers and lost 22 compared with BM25 and the original adapter. The net gain was 17.8 percentage points. A paired bootstrap over the 500 questions gave a 95% interval of 13.6 to 22.0 points.
- **Where it came from.** With the same eight retrieved facts, further training recovered 80 answers and lost nine. Changing only retrieval improved the count by 18, with a bootstrap interval for the difference that includes zero. With annotated evidence, further training gained 134 and lost 12.
- **Remaining errors.** Of the 313 wrong answers in the full system, four programs failed to execute. In 232 other cases the selected facts omitted at least one annotation. In the remaining 77 all annotated facts were available. An omitted annotation alone does not establish the cause of an error.
- **Hard cases.** The system answered 62/95 compound-product questions and 59/145 relative changes, but only 2/63 ratios of calculated amounts and 2/33 net amounts. The two smallest categories have just two questions each. See [all eight families](test-metrics.json).
- **Review.** On the separate validation set we selected a minimum source score of 0.5 by maximizing accuracy while retaining at least 30% of questions. Ambiguous or missing literals, unused steps and invalid programs also trigger review. This left 221/500 answers unflagged. Only 96/221 were correct (43.4%). Even unflagged answers need independent verification.

## What the pipeline does

1. **Retrieve.** BM25 and [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) provide lexical and semantic signals. A gradient-boosted classifier also uses row and column context, dates and amount comparisons. A BGE cross-encoder trained on positives and difficult distractors reranks its top 40. The final score combines the two log odds with weights 0.75 for the cross-encoder and 0.25 for the classifier.
2. **Generate.** Start with Qwen3-4B and the [published FinQA adapter and prompt](../lora-transfer/README.md). Train a second rank-16 adapter on 1,180 selected multi-step training examples, mixing in competing facts and varying their order. The [training log](training.json) contains the IDs and losses for 74 optimization steps. Greedy decoding allows up to 128 output tokens.
3. **Check.** The [arithmetic interpreter](../report_verify.py) accepts four operations, bounded programs, constants and references to earlier steps. It rejects malformed input and division by zero. It returns intermediate values and all possible matches to each literal. A unique matching number can still be from the wrong year, unit or table. The strictest column above requires numerical and symbolic agreement, unambiguous citations within the annotated evidence and no execution flags. This retrospective check uses reference labels unavailable in deployment.

| Top eight selected by | Mean fraction of annotations found | Questions with all annotations |
|---|---:|---:|
| BM25 | 50.90% | 71 |
| BGE alone | 50.86% | 63 |
| Reciprocal rank fusion | 54.34% | 75 |
| Gradient boosting | 63.30% | 109 |
| Cross-encoder on top 40 | 69.09% | 184 |
| Combined reranking | **72.25%** | **200** |

## Latency of a single question

[Paired timings](latency.json) cover the first 50 test questions in frozen order on an RTX 5090. With the trained generator, the optional CUDA Graph decoder lowered median latency from 951 to 444 ms and p95 from **1,844 to 832 ms**. Each path answered the same 18 questions correctly and produced identical program strings for 47/50. Three predictions differed, so the standard generator remains the default.

The timer covers query encoding, both retrieval stages, generation, parsing and review on a pre-indexed report. It excludes model loading, graph capture and document indexing. Each path was warmed up on a validation example. The measurement order alternated for successive questions. The 50 timings are single requests, distinct from the batched 500-question accuracy experiment.

## Increasing the context window

An [exploratory validation run](validation-wide.json) doubled the number of selected facts from eight to sixteen after the main experiment. Full evidence coverage rose from 38 to 54 of 80 questions. There were six newly correct answers and five regressions, moving the total from 29 to 30. Equivalent formulas fell from 20 to 19. Given this mixed result, the main comparison retains eight facts. No sixteen-fact test score is claimed.

## Scope and audit trail

The experiment uses a [custom frozen split](split.json) of the public train and development releases of [MultiHiertt](https://aclanthology.org/2022.acl-long.454/). The training set includes 3,981 arithmetic questions in 1,172 contexts. Validation has 80 distinct contexts. The test set covers 500 more. Eligibility requires an executable numeric reference consistent with the supplied answer. The test selection excludes means, single-step arithmetic and recognized earlier FinQA or TAT-QA material. It deliberately samples across operation families. Relative changes and sums together still represent 290/500.

Grouping uses the ordered collection of HTML tables. The [split builder](../report_split.py) also filters normalized question text, matching substantial tables, numeric row fingerprints and selected long paragraphs. These checks do not guarantee unseen companies, entire annual filings or absence from foundation-model pretraining. Validation can include content from earlier experiments and has a different mix of arithmetic. Results apply to this selected benchmark. Comparisons to official leaderboard numbers or to the previous 104-question TAT-QA study would mix different tasks.

[Validation records](validation-predictions.jsonl) · [Test records](test-predictions.jsonl) · [Validation metrics](validation-metrics.json) · [Test metrics](test-metrics.json) · [Screening calibration](threshold.json) · [CPU replay](../report_replay.py)
