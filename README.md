# Financial question answering with executable programs

Given a financial question and its annotated evidence, FinQANet generates a program that calculates the answer. This project tests whether changing how the decoder selects numbers improves numeric accuracy.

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
