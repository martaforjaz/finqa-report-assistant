# Training FinQANet on equivalent multi-step formulas

## Experiment design

Can changing the examples a generator learns from increase the chance that its candidate list contains a correct calculation? We adapt the target-program augmentation idea in APOLLO. Two algebraically equivalent calculations can use different intermediate steps. Training on both lets the generator learn another valid route from the same question and evidence. The original paper also studies retrieval and reinforcement learning. This experiment isolates supervised training with equivalent programs. [Sun et al., APOLLO, section 3.3](https://arxiv.org/html/2212.07249#S3.SS3)

**Comparison.** Use the existing supervised FinQANet and a generator trained on the same FinQA report partition with alternative reference formulas. Hold the evidence, candidate-construction procedure, retrieval index, numeric verifier and its selection margin fixed. Set checkpoint selection on the validation reports before measuring held-out performance.

**Test.** Reserve previously unevaluated financial questions whose original derivation requires at least two arithmetic operations. Both systems get the same question and complete evidence rows, with the reference program and answer removed. Keep TAT-QA source documents in the local data cache. Release question IDs, conversion rules and outcomes so that the comparison can be reproduced.

**Measures.** For each question, count whether the full candidate list contains any program that reaches the annotated value and passes the FinQA symbolic equivalence check. Separately count whether the chosen answer has the right numeric value, and whether its chosen formula is equivalent. The candidate list includes the generator's first output and alternatives built using training-report templates. Its coverage is an upper bound on final accuracy with that list. We also measure the total p95 latency of answering one question, from evidence preparation through candidate selection, under the same hardware, batching and warm-up conditions for both versions.
