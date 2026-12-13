# Ranking financial calculations with their source cells

The text-based ranker gained two correct formulas on the earlier FinQA benchmark. Both were five-step questions comparing UPS stock returns with a market index, in 2009 and 2013. It matched the numeric verifier question for question on the 30 new FinQA questions and all 120 external TAT-QA questions. The numeric verifier was faster on all three sets.

| Evaluation | Model | Correct value | Correct value and formula | p95 |
|---|---|---:|---:|---:|
| FinQA, earlier 120 | FinQANet / numeric verifier / text-based ranker | 56 / 57 / 59 | 54 / 54 / 56 | 39.4 / 43.9 / 49.2 ms |
| FinQA, 30 new questions on 20 reports | Same order | 10 / 11 / 11 | 8 / 9 / 9 | 43.2 / 45.8 / 52.9 ms |
| TAT-QA, 120 new questions on 120 tables | Same order | 60 / 60 / 60 | 59 / 59 / 59 | 30.8 / 33.3 / 43.7 ms |

The numeric verifier to text-based ranker change in equivalent formulas was +1.67 percentage points on the earlier FinQA set, with a paired 95% bootstrap interval from 0.00 to +4.03. The new FinQA questions came from pages studied previously with different questions. The external evaluation covers table-based arithmetic with a non-percentage target in the displayed units and compatible annotations. It measures reasoning with annotated evidence and supplied unit conventions. [FinQA results](previous-holdout/summary.json) · [New FinQA results](fresh-finqa/summary.json) · [TAT-QA results](external-tatqa/summary.json) · [Sampling and overlap checks](new/README.md)

On the external set, the text-based ranker selected equivalent formulas on 56 of 91 one-step questions and 3 of 29 multi-step questions. Of the 29 multi-step questions, 19 had no equivalent program among the generated candidates. Of the 91 one-step questions, 25 had an equivalent program that the ranker missed. [Per-question coverage](external-tatqa/candidate-diagnostics.json)

## Comparison design

The experiment changes the choice of a program from a fixed list. All arms share the frozen FinQANet generator, its revised operand decoder and the annotated evidence rows. The base arm returns the generator's first program. The numeric verifier and the new text-based ranker receive the same alternatives. The new ranker reads the question, candidate calculation and evidence for its operands. This adapts two published ideas: scoring proposed expressions against a question, and representing the table structure surrounding a number. [Generate & Rank](https://aclanthology.org/2021.findings-emnlp.195/) · [TAPAS](https://aclanthology.org/2020.acl-main.398/)

The primary outcome is a correct execution value and a formula equivalent to the reference, checked with the FinQA symbolic evaluator. Numeric accuracy, the number of gains and losses on matching questions, and per-query p95 latency are secondary outcomes. Selecting a value that occurs in two cells can satisfy symbolic equivalence even when the model associated it with the wrong cell.

1. **Development.** Fit on the existing FinQA training partition. Use its separate validation reports to select the new ranker and freeze its settings before scoring either benchmark.
2. **Paired FinQA comparison.** Repeat the 120 questions from 29 issuer/year reports used in the previous verifier experiment. The model weights and retrieval index exclude these reports, but earlier results on these questions motivated this experiment.
3. **External check.** Use compatible arithmetic questions from the public TAT-QA test set, one question per table, without fitting or selecting models on TAT-QA. Select cases by input and reference compatibility before seeing predictions. The external check measures transfer with known evidence and covers a subset of the benchmark. [TAT-QA](https://aclanthology.org/2021.acl-long.254/)
4. **Further FinQA questions.** Score all eligible numeric questions with IDs and normalized wording absent from the project's recorded evaluations and the current training and validation data. Require reports outside all three current partitions and record historical page exposure. This supplementary sample assesses new questions on a small number of previously studied financial report pages.

Timing starts before evidence preparation and ends after producing the executed answer. Each input runs individually three times per arm after warm-up, in randomized, interleaved order. The p95 is calculated across per-question median latencies. The uncertainty analysis preserves the paired comparisons and resamples report groups for FinQA and table groups for TAT-QA.

## What the model learned

We fine-tuned the first four transformer layers of BERT-base and a scalar scoring head. Each input pairs the question with a sequence of operations and descriptions of where its operands came from. The descriptions use row labels, column headers, year relationships and unit words when available. For text evidence they use words around the number. When a value has several possible sources, up to two are shown. The ranker scores every inference candidate.

Training used 5,117 FinQA questions. Each training group compared a reference-equivalent calculation with four generated alternatives, including mistakes with the right operation and different operands. The frozen generator already supplied a correct equivalent candidate for 3,923 of these questions. We allowed the gold program as a positive during training. At evaluation the ranker can select only a generated candidate. On the 120 validation questions, combining the first epoch's neural score with the existing numeric verifier produced 61 correct values with equivalent formulas and 64 correct numeric answers. The numeric verifier alone scored 59 and 61 respectively. The score combination and checkpoint were frozen for all benchmarks. [Validation grid and training settings](training.json)

## Reproduce

Use the pinned FinQA dataset, BERT weights and CUDA environment in the [setup instructions](../operand-grpo/README.md). Run the following commands from the repository root. The measured runs used one NVIDIA GeForce RTX 5090. The local ranker checkpoint for these results has SHA-256 `4ff6e058e114a32604483e653cf1c2f9d3e19a308407e682c949ada9e0311ebc`.

```sh
python semantic_verifier_split.py
python semantic_runtime.py base
python semantic_runtime.py cache
python semantic_verifier.py fit
python grounded_program_ranker.py fit
python grounded_rank_benchmark.py
```

For the external evaluation, download the pinned release to the local data cache, translate the eligible arithmetic questions and score the frozen models. The source tables remain in the cache. The [published manifest](new/tatqa-manifest.json) contains the source hash and the selected question and table IDs.

```sh
python -c "from urllib.request import urlretrieve; from grounded_tatqa_split import URL, TAT_SOURCE; urlretrieve(URL, TAT_SOURCE)"
python grounded_tatqa_split.py
python grounded_rank_benchmark.py --ids grounded-ranking/new/tatqa-manifest.json --external ../tmp/grounded-tatqa-finqa.json --output grounded-ranking/external-tatqa
python grounded_fresh_finqa.py
python grounded_rank_benchmark.py --ids grounded-ranking/new/finqa-fresh.json --output grounded-ranking/fresh-finqa
```
