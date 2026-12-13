# Scoring whole programs with the FinQANet decoder

Scoring the whole sequence recovered two reference-equivalent formulas in one UPS report on the earlier FinQA test. The extra computation gained zero formulas over the existing numeric verifier on the 30 additional FinQA questions and the 109 external TAT-QA tables.

| Evaluation | Existing numeric verifier, correct value / value and formula | Whole-program score, correct value / value and formula | p95, existing / whole-program |
|---|---:|---:|---:|
| FinQA, earlier 120 questions | 57 / 54 | 58 / 56 | 43.1 / 64.0 ms |
| FinQA, 30 additional questions on 20 reports | 11 / 9 | 11 / 9 | 42.8 / 59.9 ms |
| TAT-QA development, 109 new tables | 53 / 50 | 53 / 50 | 29.85 / 57.69 ms |

All four models got the same 50 formulas correct on the 109 external tables. End-to-end p95 was 28.06 ms for the supervised generator, 29.85 ms with the numeric verifier, 35.22 ms with the four-layer BERT ranker and 57.69 ms with whole-program scoring. On these tables 77 questions had an equivalent candidate. The model missed 27 of those. In 32 questions no candidate matched the reference formula. This last group contained 21 of the 37 multi-step questions. [Four-way comparison](external-tatqa/summary.json) · [Candidate coverage](external-tatqa/candidate-diagnostics.json)

On the earlier FinQA set, one newly correct formula calculated a five-year UPS return of −24.05%. The existing verifier had reached that value by subtracting an extra term that happened to be zero. The whole-program scorer chose the annotated two-step calculation. On a second question from the same page, it recovered both the right formula and the right value. The 30 additional questions showed zero gains and zero losses against the existing verifier. [Earlier sample](previous-holdout/summary.json) · [Additional FinQA questions](fresh-finqa/summary.json)

The numeric verifier uses the generator's preferences for the first two operands. A candidate can be plausible at the first operation and go wrong in a later step. We test whether the frozen FinQANet decoder can distinguish these cases by assigning probabilities to *every* choice in each candidate, conditioned on its preceding choices. The question, supplied evidence, generator, candidate list and numeric verifier are shared. This uses the autoregressive decoder introduced with FinQA. [FinQA paper](https://aclanthology.org/2021.emnlp-main.300/)

## Evaluation design

Use only the FinQA validation partition to choose how to account for program length and how much weight to give the existing verifier. Compare the frozen configuration against the numeric verifier on the earlier 120 FinQA questions. Use a separate set of previously unscored TAT-QA development tables to assess transfer, excluding overlaps with the FinQA data and the preceding TAT-QA test. Evaluate the previously frozen BERT ranker on the same new tables. The primary outcome is a correct number with a formula equivalent to the annotated derivation. Record numeric correctness, paired gains and losses, and p95 latency separately.

## Implementation and calibration

The decoder reads the question and evidence once. It then scores each proposed sequence of operations, source values, intermediate references and the end token. Repeated occurrences of the same surface value can have different pointer scores. The implementation sums the probabilities of matching positions at that step and continues from the most probable one. This approximates the probability over all possible source paths.

We tested length penalties and score mixtures using the separate 120-question FinQA validation set. It selected the sum of token log probabilities with no length penalty and weight 0.5 on the standardized decoder score, added to the numeric verifier score. Validation improved from 59 to 60 correct formulas and from 61 to 62 correct values. Of 4,824 validation candidates, 4,713 could be scored through the end token. A check against native greedy decoding matched every legal token score across 29 steps on five validation questions. [Calibration and decoder check](../grounded-ranking/decoder/validation.json)

## Reproduce

First prepare the models and the pinned TAT-QA test release using the [grounded ranking instructions](../grounded-ranking/README.md). Download the separate development file below and rebuild its 109-table manifest. Its arithmetic derivations identify the relevant rows only when each source operand can be mapped unambiguously to one row. [Selection rules and limitations](../grounded-ranking/new/README.md)

```sh
python whole_program_scoring.py calibrate
python grounded_rank_benchmark.py --method decoder --output whole-program-scoring/previous-holdout
python grounded_rank_benchmark.py --method decoder --ids grounded-ranking/new/finqa-fresh.json --output whole-program-scoring/fresh-finqa
python -c "from urllib.request import urlretrieve; from grounded_tatqa_dev import URL, SOURCE; urlretrieve(URL, SOURCE)"
python grounded_tatqa_dev.py
python grounded_rank_benchmark.py --method decoder --include-grounded --ids grounded-ranking/new/tatqa-dev-manifest.json --external ../tmp/grounded-tatqa-dev-finqa.json --output whole-program-scoring/external-tatqa
```
