# Training FinQANet on equivalent multi-step formulas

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
