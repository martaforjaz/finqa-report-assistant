# Scoring whole programs with the FinQANet decoder

The numeric verifier uses the generator's preferences for the first two operands. A candidate can be plausible at the first operation and go wrong in a later step. We test whether the frozen FinQANet decoder can distinguish these cases by assigning probabilities to *every* choice in each candidate, conditioned on its preceding choices. The question, supplied evidence, generator, candidate list and numeric verifier are shared. This uses the autoregressive decoder introduced with FinQA. [FinQA paper](https://aclanthology.org/2021.emnlp-main.300/)

## Evaluation design

Use only the FinQA validation partition to choose how to account for program length and how much weight to give the existing verifier. Compare the frozen configuration against the numeric verifier on the earlier 120 FinQA questions. Use a separate set of previously unscored TAT-QA development tables to assess transfer, excluding overlaps with the FinQA data and the preceding TAT-QA test. Evaluate the previously frozen BERT ranker on the same new tables. The primary outcome is a correct number with a formula equivalent to the annotated derivation. Record numeric correctness, paired gains and losses, and p95 latency separately.
