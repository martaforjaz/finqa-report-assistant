# Financial program verification on new reports

## Evaluation protocol

We reserved 120 numeric questions from the remaining 29 eligible issuer/year reports that had never been used to evaluate or select models in this project. They cover 24 issuers. Sampling cycled through the reports to avoid letting the largest report dominate. The maximum contribution of any one report is seven questions. The validation set contains one question from each of 120 other reports. The training partition contains 5,219 questions from 605 reports. The split excludes normalized question duplicates and identical test-page contents from training.

These questions come from the public FinQA training partition. Earlier model weights had been exposed to them, so this experiment starts from the pretrained BERT encoder and retrains FinQANet on the new training partition. The three arms share its supervised checkpoint, inference code, decoder correction and annotated evidence rows. This experiment evaluates reasoning given the relevant rows.

## Models and scoring

1. **FinQANet** produces a single program using its revised operand decoder.
2. **Numeric verifier** reorders alternatives using a classifier supervised by agreement with the execution answer.
3. **Formula verifier** uses the same inference candidates and features. During training it also sees alternatives with reversed operands, values drawn from another year, and computations that can reach the annotated number by coincidence. Its positive label requires a correct execution value and agreement with the reference formula under the FinQA symbolic evaluator.

The generator checkpoint is selected by validation execution accuracy, as in the existing implementation. The numeric verifier preserves the earlier validation procedure. The new verifier uses formula-equivalent answers for model selection. All selection happens before evaluating the test. Both verification arms retain the generator's greedy program among their candidates. Training-only reference programs and extra negative candidates are excluded from test-time inference.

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
```

[Split IDs](split.json) · [Upstream FinQA evaluator](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py)
