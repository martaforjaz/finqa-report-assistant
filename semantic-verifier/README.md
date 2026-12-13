# Financial program verification on new reports

All three models returned the correct value with a formula equivalent to the reference on the **same 54 of 120 questions**. Training on symbolic equivalence and hard negatives changed one of the generator's predictions and gained zero correct formulas.

| Frozen model | Correct value | Correct value and formula | Pure operand errors | Order errors | p95 per question |
|---|---:|---:|---:|---:|---:|
| FinQANet with the existing decoder correction | 56 | 54 | 25 | 1 | 38.7 ms |
| FinQANet with the numeric verifier | 57 | 54 | 27 | 1 | 42.9 ms |
| FinQANet with the formula verifier | 56 | 54 | 26 | 1 | 43.1 ms |

For a question about the five-year return on UPS stock, the numeric verifier reached the reference value of −24.05%. Its program subtracted an extra term that happened to be zero because a table entry was 100. The term would change with that entry even though the reference calculation uses only the ending value and a fixed starting value. This case accounts for the entire one-answer gain over the base. Across the 29 reports, the paired bootstrap 95% interval for the numeric accuracy gain was 0.00 to 2.63 percentage points. [Predictions](predictions.jsonl) · [Metrics and error counts](summary.json) · [Report-level intervals](paired-intervals.json)

The candidates included a correct, equivalent formula on **88** questions. The verifier chose it on 54 and missed it on **34**. On the other **32** questions the generator never offered an equivalent formula. The 88 measures the ceiling for a selector using this candidate set. A useful next experiment would score each candidate jointly with the question and the row, year and units for each number, using mistakes generated on training reports as contrasting examples. Shen et al. trained a generator and ranker jointly on math word problems. A financial-table adaptation would need independent evaluation. [Candidate coverage](candidate-coverage.json) · [Generate & Rank](https://aclanthology.org/2021.findings-emnlp.195/)

## Evaluation protocol

We reserved 120 numeric questions from the remaining 29 eligible issuer/year reports that had never been used to evaluate or select models in this project. They cover 24 issuers. Sampling cycled through the reports to avoid letting the largest report dominate. The maximum contribution of any one report is seven questions. The validation set contains one question from each of 120 other reports. The training partition contains 5,219 questions from 605 reports. The split excludes normalized question duplicates and identical test-page contents from training.

These questions come from the public FinQA training partition. Earlier model weights had been exposed to them, so this experiment starts from the pretrained BERT encoder and retrains FinQANet on the new training partition. The three arms share its supervised checkpoint, inference code, decoder correction and annotated evidence rows. This experiment evaluates reasoning given the relevant rows.

## Models and scoring

1. **FinQANet** produces a single program using its revised operand decoder.
2. **Numeric verifier** reorders alternatives using a classifier supervised by agreement with the execution answer.
3. **Formula verifier** uses the same inference candidates and features. During training it also sees alternatives with reversed operands, values drawn from another year, and computations that can reach the annotated number by coincidence. Its positive label requires a correct execution value and agreement with the reference formula under the FinQA symbolic evaluator.

The generator checkpoint is selected by validation execution accuracy, as in the existing implementation. The numeric verifier preserves the earlier validation procedure. The new verifier uses formula-equivalent answers for model selection. All selection happens before evaluating the test. Both verification arms retain the generator's greedy program among their candidates. Training-only reference programs and extra negative candidates are excluded from test-time inference.

The generator trained on 5,036 usable examples. The formula verifier trained on 116,785 candidates from 2,600 questions, including 3,047 wrong-order examples, 4,933 wrong-year examples and 597 examples that reproduced the numeric answer with an inequivalent formula. These categories can overlap. All three models obtained 61 correct values and 59 equivalent formulas on the separate validation set at the frozen settings. The tie rule retained the numeric verifier. [Generator training](supervised.json) · [Verifier training and validation grid](training.json)

The benchmark removes annotated programs and answers from the input and re-executes predictions with the official evaluator after inference. Execution accuracy is the fraction giving the reference numeric result to five decimal places. The stricter measure requires both the correct number and a symbolically equivalent program. A formula using the right numeric values can still cite the wrong occurrence when a value repeats, so this metric cannot establish cell-level attribution.

Latency includes preparing the evidence, tokenizing, model inference and executing the chosen program. Each arm sees the same questions in interleaved, randomized order, with three measurements per question. p95 is the 95th percentile of the per-question medians after warm-up. The paired uncertainty estimates resample whole issuer/year reports.

## Reproduce

Use the Python environment, BERT weights and pinned FinQA source tree from the [FinQANet setup](../operand-grpo/README.md). From the repository root run the following commands. The training and timing scripts require a CUDA GPU.

```sh
python semantic_verifier_split.py
python semantic_runtime.py base
python semantic_runtime.py cache
python semantic_verifier.py fit
python semantic_benchmark.py
python semantic_report_intervals.py semantic-verifier/predictions.jsonl
python semantic_candidate_coverage.py
```

[Split IDs](split.json) · [Upstream FinQA evaluator](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py)
