# Financial question answering with executable programs

Given a financial report excerpt, the system retrieves table cells and paragraphs, generates a calculation with Qwen3-4B and links each number to its possible sources. In this [worked example](report-evaluation/example-output.json), revenue rises from 1,000 to 1,250 dollars. The program subtracts the starting value and divides the difference by that same value to get a 25% increase. You can trace both inputs to the original cells.

[Run the example](report-evaluation/REPRODUCE.md#ask-a-question) · [Verify the records on CPU](report-evaluation/REPRODUCE.md#verify-the-archive-without-a-gpu) · [Inspect the inference benchmark](report-evaluation/gpu/tensorrt-llm/README.md)

| Experiment | Baseline | Compared configuration | What changed |
|---|---:|---:|---|
| [End-to-end accuracy](report-evaluation/README.md) | 98/500 | **187/500** | Hybrid retrieval and additional LoRA training gained 89 correct answers. |
| [Single-request p95 on an RTX 5090](report-evaluation/gpu/tensorrt-llm/README.md) | 799.3 ms | **413.6 ms** | TensorRT-LLM cut p95 by 48.3%, with one fewer correct answer and 275 MiB more peak GPU memory above idle. |
| [Optional grouped evidence](report-evaluation/evidence-followup/README.md) | 50/124 | **53/124** | Six answers improved and three regressed. The result was inconclusive. |

The first two experiments use the same 500 MultiHiertt questions. The accuracy study uses batches. The latency study issues one question at a time with different decoders. The third study uses a separate sample. None of these runs includes OCR or finding the right document in a library.

## Retrieving evidence and generating programs

On **500 multi-step questions from 500 held-out MultiHiertt contexts**, hybrid retrieval and additional Qwen3-4B LoRA training increased correct answers from **98 to 187**. With the annotated facts supplied, extra training increased correct answers from **235 to 357**. The second comparison measures generation with ideal evidence.

| Evidence | Generator | Correct answers | Equivalent formulas |
|---|---|---:|---:|
| BM25 top 8 | Published FinQA adapter | 19.6% | 62/500 |
| Hybrid top 8 | Published FinQA adapter | 23.2% | 80/500 |
| Hybrid top 8 | Additional LoRA | **37.4%** | **158/500** |
| Annotated facts | Published FinQA adapter | 47.0% | 192/500 |
| Annotated facts | Additional LoRA | **71.4%** | **306/500** |

The hybrid retriever found every annotated source for 200 questions, up from 71 with BM25. The full system still missed 313 answers. Source matches and valid arithmetic alone cannot establish financial correctness. This is a research benchmark on structured report excerpts.

[Methods, limitations and paired results](report-evaluation/README.md) · [Frozen split](report-evaluation/split.json) · [All predictions](report-evaluation/test-predictions.jsonl) · [Review policy](report_verify.py)

### Follow-up on 124 additional questions

The optional `--bundles` mode searches for missing years or named operands, groups related cells and checks the proposed arithmetic against those sources. In a [paired follow-up](report-evaluation/evidence-followup/README.md), it retrieved every annotated source for **74/124** questions, up from **68/124**. Correct answers with an equivalent formula rose from 48 to 49. On the 31 questions without detected overlap with earlier FinQA or TAT-QA material, correct answers fell from 10 to 9. The original retrieval and verification policy remains the default.

## CUDA inference and table-aware retrieval

In a [paired comparison with TensorRT-LLM](report-evaluation/gpu/tensorrt-llm/README.md), end-to-end p95 fell **48.3%**, from **799.3 to 413.6 ms** on an RTX 5090. Both configurations used the same prompts and evidence. TensorRT-LLM answered 185/500 correctly versus 186/500 for the projected CUDA Graph and used about 275 MiB more peak GPU memory above idle. This compares two runtime configurations on the same device, including the cost of communicating with the local Linux worker.

On the same 500 questions, a buffered CUDA Graph with a smaller arithmetic vocabulary reduced median request latency from **505.4 to 492.1 ms** on an RTX 5090. Both decoders got the same **186/500** answers right. Request p95 went from 836.9 to 815.1 ms, but the paired interval includes zero change. These single-request timings include retrieval on a pre-indexed report, generation and verification.

Separately, reserving slots for paragraphs above highly ranked tables raised complete evidence coverage from **200 to 231 of 500** at a fixed eight-source budget. With batches of 32, this policy gained seven correct answers and lost seven, leaving accuracy at **185/500**. Standard Transformers generation was faster than the projected graph for batches of this size. [Paired results, code, controls and limitations](report-evaluation/gpu/README.md)

On **80 validation questions**, using FP8 for 2.69 billion feed-forward weights reduced peak inference memory allocated by PyTorch by **9.2%**. Both BF16 and FP8 got 29 answers right, with one gain and one loss. Neither FP8 nor INT8 increased throughput in this short trial. [Precision and memory comparison](report-evaluation/gpu/README.md#fp8-and-int8-experiment)

## Earlier FinQANet experiments on annotated evidence

A decoder correction for repeated operands and percentage-change denominators improved execution accuracy on two paired evaluations. The input to both variants was the question and its annotated evidence rows.

| Evaluation | Original FinQANet | With operand correction | Answers gained / lost |
|---|---:|---:|---:|
| Earlier 120-question sample | 49/120 | 60/120 | 11 / 0 |
| Separate 120-question sample, one question per held-out issuer/year | 42/120 | 52/120 | 10 / 0 |

For the second row, the generator was retrained with validation and test reports excluded. Both decoders used the same supervised checkpoint. On that split, an auxiliary loss for predicting the set of operands scored 43/120 alone and 48/120 with the correction. The two rows use different models and samples. [Split](argument-set-split.json) · [Training](argument_set_experiment.py) · [Original outputs](argument-set-0-0-results.jsonl) · [Corrected outputs](argument-set-0-1-results.jsonl)

A later operand-only GRPO experiment corrected six answers and lost five. Its held-out score moved from 45 to 46 out of 120 and its validation accuracy fell. The supervised model is the reference for subsequent comparisons. [Training, audit and timings](operand-grpo/README.md)

## Checking both the value and the calculation

On 120 questions from 29 newly held-out reports, the supervised generator, the numeric verifier and a new formula verifier all produced the correct value with an equivalent formula on the **same 54 questions**. They returned the correct numeric value on 56, 57 and 56 questions respectively. The numeric verifier's extra answer came from a calculation that happened to give the right value for one UPS report. An equivalent formula was available among the candidates on 88 questions. This leaves 34 missed opportunities to select a correct formula and 32 questions requiring better candidates. [Experiment, timings and per-question results](semantic-verifier/README.md)

A four-layer BERT ranker then read each proposed formula with the question and the source of each operand. It raised correct formulas from 54 to 56 on the same 120 FinQA questions. The two gains came from closely related stock-return questions for one issuer. On 30 further FinQA questions and 120 external TAT-QA tables, both verifiers got exactly the same formulas right, 9 and 59 respectively. The existing numeric verifier was faster on both sets. [Grounded program ranking and independent evaluation](grounded-ranking/README.md)

Scoring each full program with the original decoder also raised the earlier score from 54 to 56. On a second, independently reserved set of 109 TAT-QA tables, all four methods returned the correct value on the same 53 questions and the correct value with an equivalent formula on the same 50. Whole-program scoring increased p95 latency from 29.85 to 57.69 ms relative to the numeric verifier. The numeric verifier remains the reference. Across the two external samples, 40 of 66 multi-step questions had no equivalent formula in the candidate list. Improving the programs the generator proposes would directly address those errors. [Whole-program scoring and four-way comparison](whole-program-scoring/README.md)

## Training the generator on equivalent formulas

We adapted APOLLO's target-program augmentation and verified 3,586 alternative formulas for 1,926 FinQA training questions. On **309 new multi-step TAT-QA questions**, the archived system proposed a correct formula on 160 and returned 76 correct final answers. Training with equivalent formulas reached **195 and 84**, while a matched retrain on the original targets reached **193 and 122**. The set contained 264 arithmetic means. On a separate 120-table percentage-change challenge, the archived and original-target models returned 105 correct values each, versus 100 for the augmented model. The improvement over the archive did not establish a final-answer advantage for augmentation over ordinary retraining. [Models, timings and paired results on 429 tables](apollo-augmentation/README.md) · [APOLLO](https://aclanthology.org/2024.lrec-main.122/)

## Ranking alternative programs with table evidence

The strongest of the new program-selection methods on the additional questions was a trained verifier that checks how candidate numbers line up with the table. It combines candidate programs from FinQANet with formula patterns retrieved from similar training questions. The verifier uses row labels, calendar years in the column headers, the decoder's scores for each number, and properties of the executed result. We independently implemented these ideas drawing on Wang et al.'s work on fine-grained evidence and prior work on retrieving similar question/program pairs. [Wang et al.](https://arxiv.org/abs/2206.08506) · [Case-Based Reasoning Approach for Solving Financial Question Answering](https://arxiv.org/abs/2405.13044)

| Evaluation | Base → verifier, correct answers | Correct answers with equivalent programs | Gained / lost answers | p95, base → verifier |
|---|---:|---:|---:|---:|
| Original 120 held-out questions | 45 → 46 | 41 → 42 | 1 / 0 | 41.7 → 45.1 ms |
| Further 120 questions on 115 of the same reports | 50 → 54 | 47 → 50 | 4 / 0 | 41.4 → 44.2 ms |

All 120 original baseline programs matched the archived supervised predictions. The verifier was trained on candidates for 2,600 training questions. A 120-question validation set determined how strongly to favor the original prediction. The same verifier and selection rule were used in both evaluations. Both versions received annotated evidence. The tests measure numerical reasoning given that evidence. Program agreement was checked separately with the official FinQA symbolic evaluator. [Test predictions](candidate-rerank/predictions.jsonl) · [Further questions](candidate-rerank/confirmation/predictions.jsonl) · [Symbolic audit](candidate-rerank/confirmation/program-audit.json)

The confirmation gain includes three newly correct formulas and one coincidental answer. For a Teleflex question, the reference calculation was 0.1 divided by 2. The selected program subtracted 5% from 0.1. Both yield 0.05. Pure operand errors also rose from 21 to 23 on this set. Across the 66 remaining errors, 35 had an answer-correct program among the candidates and 31 had none. These counts suggest evaluating candidate selection and generation separately, and training the verifier to recognize the correct calculation as well as the correct number. [Coverage by question](candidate-rerank/confirmation/coverage.json) · [Code](candidate_reranker.py)

We also trained a separate operand scorer on 27,321 numeric source occurrences, using the question, row text, column header and operand position. Its best active setting tied the base on validation (62/120), then tied on both test sets (45/120 and 50/120). The validation rule retained the base. [Cell-scoring experiment](cell_grounding.py) · [Validation](cell_grounding_results/validation.json) · [Confirmation](cell_grounding_results/confirmation-summary.json)

To reproduce, first train the supervised checkpoint using the [environment and base training command](operand-grpo/README.md). Run these commands from the repository root.

```sh
python candidate_reranker.py cache
python candidate_reranker.py fit
python candidate_reranker.py test
python candidate_reranker.py coverage
python candidate_reranker.py test --ids operand-grpo/confirmation-ids.json --output candidate-rerank/confirmation
python candidate_reranker.py coverage --ids operand-grpo/confirmation-ids.json --output candidate-rerank/confirmation
python check_program_equivalence.py candidate-rerank candidate-rerank/confirmation
```

## Selecting programs by their executed values

Inspired by Shi and colleagues, we tested whether multiple generated programs agreed on the same financial answer. We took the corrected greedy program and 16 operand-sampled programs from the frozen supervised model, executed them on the supplied evidence, and chose the most frequent valid numeric answer, breaking ties in candidate order. This is a single-input adaptation of execution-based selection. The original MBR-EXEC method also compares programs on multiple inputs. [Shi et al., EMNLP 2022](https://aclanthology.org/2022.emnlp-main.231/)

| Evaluation | Greedy | Execution vote | At least one correct candidate among 17 |
|---|---:|---:|---:|
| Previously evaluated 120 questions on held-out reports | 45 | 45 | 59 |
| 120 further questions on 115 of those held-out reports | 50 | 50 | 65 |

On the further questions, voting gained four answers and lost four. The figure of 65 counts questions where a candidate reached the reference answer, even if the selector chose a different one. It measures the opportunity for better selection. The second set was fixed before either new selection method was scored and excludes previously evaluated question IDs. It shares report families with the first set. Both tests use annotated evidence and the same report-disjoint supervised checkpoint. [Code](execution_voting.py) · [Further question IDs](operand-grpo/confirmation-ids.json) · [Paired outputs and timings](operand-grpo/execution-voting.jsonl)

## FinQANet results

We trained the official BERT-base generator on 6,025 examples. The fourth epoch had the highest execution accuracy on a separate 120-question validation set. Both variants below use that same checkpoint. In a prior error analysis, 16 of 30 operand errors used the same number twice in the first operation. The revised decoder compares alternative numbers for each position when a value is repeated and checks the denominator in percentage-change programs.

| Outcome on the same 120 new questions | Original decoder | Revised operand selection |
|---|---:|---:|
| Correct numeric answer | 49 (40.8%) | 60 (50.0%) |
| Operand error | 39 | 28 |
| Confirmed operation error | 13 | 15 |
| Isolated scale error | 3 | 5 |
| Mixed or unresolved error | 16 | 12 |
| Invalid answer | 0 | 0 |

The revised decoder changed 36 programs, corrected 11 answers and retained all 49 original correct answers.

**Example.** A question asked for market capitalization on February 11, 2011. The original program multiplied 397,612,895 shares by the same share count. The revised program multiplied those shares by the price of $56.73 per share.

**Limits.** Both decoders received the annotated evidence rows. This experiment measures reasoning once the evidence is available. End-to-end document retrieval needs a separate evaluation. The 120 numeric questions were new, but their report pages had appeared in earlier evaluations. Fifteen questions shared a page with the validation set used to select the checkpoint. These results describe this sample and do not establish accuracy on unseen reports.

[Paired predictions and error labels](operand-logits-results.jsonl) · [Sample IDs and seed](operand-logits-manifest.json) · [Decoder comparison](operand_logits.py) · [Training and checkpoint selection](train_official.py) · [Official FinQA project](https://github.com/czyssrs/FinQA)

## Earlier Qwen retrieval experiment

Compare three local inference pipelines on questions about real financial report excerpts. Each query starts with a known report. Finding the report in a library, OCR and PDF extraction are outside this experiment.

### Run

Use Python 3.11, the requests package, llama.cpp server build 6500 and the Qwen2.5-0.5B-Instruct GGUF. The model file used for the recorded run has SHA-256 74a4da8c9dfbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db. The run used an 8-thread CPU backend with a single inference slot.

```sh
git clone https://github.com/czyssrs/FinQA.git
git -C FinQA checkout 0f16e2867befa6840783e58be38c9efb9229d742
python -m pip install requests
llama-server -m model.gguf --host 127.0.0.1 --port 18671 -c 8192 -t 8 -np 1
```

With the server running, use another terminal:

```sh
python ask.py FinQA/dataset/test.json DG/2005/page_44.pdf-3
python benchmark.py FinQA/dataset --count 120 --output rerun.jsonl
python analyze.py rerun.jsonl
```

The single-question CLI accepts an optional question and returns the answer, arithmetic expression and rows shown to the model. Rows shown are candidates, not verified citations. The benchmark refuses to overwrite its raw trace. The analysis writes summary.json and audit.csv next to the supplied trace.

### Evaluation

The official public test split contains 1,147 questions, including 1,127 numeric answers and 20 categorical answers. The experiment draws 120 numeric questions without replacement with Python seed 20261209. All three variants see the same questions. The numeric grammar does not support yes/no. The public test may have been present in model pretraining. The benchmark involves no training or test-set prompt selection.

* **Full report.** Supply all nonempty narrative lines and table data rows, with column labels, and ask the model for an arithmetic expression and numeric answer.
* **Retrieved rows.** Build a BM25 index of the individual report's rows for each query and supply the six highest-ranked rows in document order. Use exactly the same model, grammar and system prompt.
* **Retrieved rows + Python.** Run the same retrieval and decoding in a separate request. Stop at the equals sign and compute the model's expression with an allowlisted Python AST interpreter. The interpreter supports literal numbers, parentheses, addition, subtraction, multiplication and division. Unsupported expressions, zero division and incomplete generations count as failures. No Python code supplied by the model is executed.

The prompt requests decimal fractions for percentage changes and proportions. The system does not automatically accept a value 100 times larger than the reference. Compare numeric execution answers after rounding to five decimal places, consistent with the dataset's execution rounding. Each variant gets one warm-up request on a development question. Generation uses greedy decoding, a 96-token cap, disabled prompt caching and no batching. Input includes only question, table and narrative. Gold programs, answers and relevant-row annotations are accessed for scoring after prediction (except numeric-answer type for sampling).

Latency measures one request at a time. It includes row formatting, retrieval where applicable, HTTP, tokenization, CPU inference and output processing. It excludes model startup, data-file reading, disk logging and scoring. Variant order is shuffled per question with a fixed seed. p95 is the 114th ordered observation out of 120 (nearest rank). Differences of p95 are not percentiles of question-by-question differences.

### Error attribution

The primary audit uses disjoint categories from analyze.py. An incorrect output cannot always be assigned a single cause. The raw trace also has a simpler operand-set diagnostic; use the CSV category and the summary for the reported attribution.

* **calculation_only**: the model supplied a wrong number, yet evaluating its own expression gives the reference answer. This includes premature rounding and does not uniquely prove its evidence chain.
* **operand_only**: the operation tree matches the reference, preserving fixed constants and allowing commutative swaps. Its operands or their placement make the result wrong. The model's reported number agrees with its expression.
* **operand_and_calculation**: the same operation-tree check, plus an inconsistent reported number.
* **other** and **other_and_calculation**: wrong expression without a unique operand-only attribution. These include wrong formulas or units, simultaneous mistakes and gold table aggregations. The latter category also has an inconsistent reported number.
* **invalid**: missing or unusable numeric output, invalid expression, or generation limit. A valid correct final answer is credited before error classification.

An arithmetic inconsistency is observable; it is not necessarily the sole cause of the failure. Conversely, zero arithmetic inconsistencies for the Python pipeline is by construction. Equal numeric values can come from the wrong row. Gold-row coverage is a separate retrieval diagnostic.

### Recorded results

On the same 120 numeric test questions, full context scored 0, BM25 plus the model scored 1, and BM25 plus Python scored 2. End-to-end p95 was 4,337 ms, 1,772 ms and 1,793 ms respectively. BM25 retained all annotated evidence rows on 81 questions. These results describe this small local model, constrained decoder and sample.

See audit.csv for every prediction and summary.json for paired changes and disjoint error counts. verified.jsonl is the scored trace. results.jsonl is the original timing trace. The server used a different stop flag from the legacy flag read during timing. verify_stops.py repeated all potentially truncated outputs that initially had usable answers, asserted identical raw outputs, and excluded 40 incomplete expressions without changing the original timings. benchmark.py now reads the current stop flag directly.

### Frozen comparison on six arithmetic families, excluding means

On 104 previously unused TAT-QA tables (one multi-step question per table, gold evidence supplied), the current system proposed an equivalent formula on 29 questions and returned 28 correct answers. Retraining on original formulas raised proposal coverage to 31 and returned 28 correct answers. Both selected an equivalent formula on 27 questions. The retrain gained two totals and lost two relative changes. Neither proposed an equivalent formula for any of the 32 ratios of calculated amounts. End-to-end p95 after evidence selection was 46.2 ms and 27.7 ms respectively on an RTX 5090, using the per-question median of three interleaved runs. The sample is intentionally stratified and several families are small. [Locked sample](diverse-evaluation/manifest.json) · [Paired results by family](diverse-evaluation/results/summary.json)

### Transfer with a published FinQA LoRA

With annotated evidence rows, the published Qwen3-4B FinQA adapter returned 78/104 correct answers (72 equivalent formulas) on the six-family test, versus 28/104 (27 equivalent formulas) for both prior systems. On 30 new tables it returned 25/30 (24 equivalent formulas), versus 17/30 and 16/30 for the frozen baselines. Of the new examples, 24 were relative changes. The adapter took about 1.1 seconds per question at p95 on an RTX 5090. [Methods, model credit and per-question results](lora-transfer/)
