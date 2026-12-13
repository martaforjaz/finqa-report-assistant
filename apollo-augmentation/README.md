# Training FinQANet on equivalent multi-step formulas

## Results on 309 new questions

Training on equivalent programs raised candidate coverage from 160 to 195 questions compared with the archived model. A retrain on the original targets already reached 193. That control produced 122 correct final values, compared with 84 after augmentation. The archived system produced 76. All three used the same frozen numeric verifier.

| Generator | At least one equivalent candidate | Correct final value | Correct final value and formula | End-to-end p95 |
|---|---:|---:|---:|---:|
| Archived current model | 160/309 | 76/309 | 56/309 | 47.71 ms |
| Retrained, original formulas | 193/309 | 122/309 | 116/309 | 30.38 ms |
| Retrained, equivalent formulas | 195/309 | 84/309 | 75/309 | 47.30 ms |

Compared with the archive, augmentation added a correct candidate on 44 questions and lost it on nine. Final numeric accuracy gained 59 answers and lost 51. That net gain of eight came from nine more correct answers on the first 120 questions and one fewer on the 189-question confirmation set. Compared with the fresh control, augmentation gained 24 and lost 22 on candidate coverage and gained 32 and lost 70 on final numeric answers. The paired 95% interval for the coverage change against the control was −3.56 to +4.85 percentage points. For final numeric accuracy it was −18.45 to −6.15 points. Intervals resample tables within each cohort and describe uncertainty over questions in these runs. [Pooled counts, latency and intervals](pooled.json) · [First 120](external-multistep/summary.json) · [Further 189](external-confirmation/summary.json)

On the 264 arithmetic means, the augmented generator offered an equivalent formula on 194 questions and returned 84 correct final values. On the 45 other calculations, it offered an equivalent formula once and returned zero correct values. The original-target retrain returned 120 correct means and two correct answers to the other calculations. With an equal budget of at most ten candidates per question, candidate coverage was 152 for the archived model, 186 for the control and 189 after augmentation. The verifier retained the augmented generator's first program in 308 of 309 cases. It had been trained using the archived model's candidates. [Per-family and matched-budget results](pooled.json)

## Separate percentage-change challenge

| Generator | At least one equivalent candidate | Correct final value | Correct final value and formula | End-to-end p95 |
|---|---:|---:|---:|---:|
| Archived current model | 116/120 | 105/120 | 104/120 | 33.79 ms |
| Retrained, original formulas | 116/120 | 105/120 | 104/120 | 34.74 ms |
| Retrained, equivalent formulas | 117/120 | 100/120 | 95/120 | 39.83 ms |

The one-question increase in full-list coverage came with more candidates per question, about 51 after augmentation and 36 for the archive. Comparing the same budget of up to ten per question, coverage fell from 114 to 111. The augmented model gained five final numeric answers and lost ten relative to the archive. Its 100 numeric successes also matched the displayed signed percentage at two decimal places. The result gives little reason to replace the numeric verifier's current generator with the augmented checkpoint. The original-target retrain is a stronger comparator on the mean-heavy set and matches the archived model's percentage-change accuracy. [Paired predictions, counts and latency](external-percentage-change/summary.json)

## Experiment design

Can changing the examples a generator learns from increase the chance that its candidate list contains a correct calculation? We adapt the target-program augmentation idea in APOLLO. Two algebraically equivalent calculations can use different intermediate steps. Training on both lets the generator learn another valid route from the same question and evidence. The original paper also studies retrieval and reinforcement learning. This experiment isolates supervised training with equivalent programs. [Sun et al., APOLLO, section 3.3](https://arxiv.org/html/2212.07249#S3.SS3)

**Comparison.** Use the existing supervised FinQANet and a generator trained on the same FinQA report partition with alternative reference formulas. Hold the evidence, candidate-construction procedure, retrieval index, numeric verifier and its selection margin fixed. Set checkpoint selection on the validation reports before measuring held-out performance.

**Test.** Reserve previously unevaluated financial questions whose original derivation requires at least two arithmetic operations. Both systems get the same question and complete evidence rows, with the reference program and answer removed. Keep TAT-QA source documents in the local data cache. Release question IDs, conversion rules and outcomes so that the comparison can be reproduced.

**Measures.** For each question, count whether the full candidate list contains any program that reaches the annotated value and passes the FinQA symbolic equivalence check. Separately count whether the chosen answer has the right numeric value, and whether its chosen formula is equivalent. The candidate list includes the generator's first output and alternatives built using training-report templates. Its coverage is an upper bound on final accuracy with that list. We also measure the total p95 latency of answering one question, from evidence preparation through candidate selection, under the same hardware, batching and warm-up conditions for both versions.

**Sample composition.** We locked a primary set of 120 and a confirmation set of 189 distinct tables before running either model. The source is the public TAT-QA training release, used only for evaluation in this project. Most compatible multi-step derivations are arithmetic means. We report results separately for means and other calculations. Before viewing model results, we also specified a separate challenge of percentage changes on additional tables to assess a second, common calculation. TAT-QA provides no issuer/year identifiers for these tables, so separation is checked by ID, wording and content. [TAT-QA](https://aclanthology.org/2021.acl-long.254/)

## What changed in training

We replace an original multi-step training target with an equivalent one on approximately half of its presentations when a verified alternative is available. For example, `(a + b) / c` can be taught as `a / c + b / c` for nonzero `c`. Other transformations swap operands in addition or multiplication, regroup sums and products, or compute independent intermediate steps in a different order and update their references. We verify symbolic equivalence and agreement with the annotated numeric answer, then repeat the checks after encoding and decoding the target as FinQANet token IDs. The reference examples in the training log also pass substitutions with exact rational numbers.

The split contained 5,036 usable training questions. For 1,926 multi-step questions there were 3,586 verified alternative targets. The training data, pretrained BERT initialization procedure, batch order, optimizer, number of updates, and validation checkpoint criterion match the control. Equivalent formulas can have different lengths, so the number of supervised output tokens can differ. The verifier and its template library come from the current system and are used unchanged with all generators.

We include a fresh run with the original targets to measure variation from retraining. Its validation counts over four epochs were 35, 50, 51 and 59, versus 35, 41, 55 and 61 in the archived run. An extra comparison against this fresh control helps interpret changes from augmentation. Each configuration has a single training run. [Original-target retraining](training-control.json) · [Augmented-target training](training-augmented.json)

The augmented run scored 42, 48, 52 and 51 on the same 120-question validation set. The checkpoint from epoch three was selected by the pre-existing numeric accuracy rule. Its first three epochs contained 2,882 presentations of alternative formulas in 1,260 optimizer updates. The remaining epoch was evaluated and discarded.

## Reproduce the two main cohorts

Use the FinQA environment and pretrained BERT files described in the [model setup](../operand-grpo/README.md). Prepare the original generator, template index and verifier using the [existing experiment](../semantic-verifier/README.md). In the data cache, place the pinned TAT-QA documents for the earlier [test and development sets](../grounded-ranking/new/README.md). Fetch the training release used for the new evaluation, then run from the repository root.

```sh
python -c "from urllib.request import urlretrieve; from apollo_eval_split import URL, SOURCE; urlretrieve(URL, SOURCE)"
python apollo_eval_split.py
python apollo_generator.py control
python apollo_generator.py augmented
python apollo_benchmark.py --include-control
python apollo_benchmark.py --include-control --ids apollo-augmentation/new-confirmation.json --external ../tmp/apollo-confirmation-finqa.json --output apollo-augmentation/external-confirmation
python apollo_pooled_results.py
```

The [sampling details](sampling.md) describe how the evidence rows were inferred from the original derivation and how percentage targets were converted to decimal ratios. Run the following commands to reproduce the separate percentage-change test.

```sh
python apollo_percent_split.py
python apollo_benchmark.py --include-control --ids apollo-augmentation/new-percentage-change.json --external ../tmp/apollo-percent-finqa.json --output apollo-augmentation/external-percentage-change
```
