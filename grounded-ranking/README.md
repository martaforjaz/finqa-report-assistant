# Ranking financial calculations with their source cells

## Comparison design

The experiment changes the choice of a program from a fixed list. All arms share the frozen FinQANet generator, its revised operand decoder and the annotated evidence rows. The base arm returns the generator's first program. The numeric verifier and the new text-based ranker receive the same alternatives. The new ranker reads the question, candidate calculation and evidence for its operands. This adapts two published ideas: scoring proposed expressions against a question, and representing the table structure surrounding a number. [Generate & Rank](https://aclanthology.org/2021.findings-emnlp.195/) · [TAPAS](https://aclanthology.org/2020.acl-main.398/)

The primary outcome is a correct execution value and a formula equivalent to the reference, checked with the FinQA symbolic evaluator. Numeric accuracy, the number of gains and losses on matching questions, and per-query p95 latency are secondary outcomes. Selecting a value that occurs in two cells can satisfy symbolic equivalence even when the model associated it with the wrong cell.

1. **Development.** Fit on the existing FinQA training partition. Use its separate validation reports to select the new ranker and freeze its settings before scoring either benchmark.
2. **Paired FinQA comparison.** Repeat the 120 questions from 29 issuer/year reports used in the previous verifier experiment. The model weights and retrieval index exclude these reports, but earlier results on these questions motivated this experiment.
3. **External check.** Use compatible arithmetic questions from the public TAT-QA test set, one question per table, without fitting or selecting models on TAT-QA. Select cases by input and reference compatibility before seeing predictions. The external check measures transfer with known evidence and covers a subset of the benchmark. [TAT-QA](https://aclanthology.org/2021.acl-long.254/)

Timing starts before evidence preparation and ends after producing the executed answer. Each input runs individually three times per arm after warm-up, in randomized, interleaved order. The p95 is calculated across per-question median latencies. The uncertainty analysis preserves the paired comparisons and resamples report groups for FinQA and table groups for TAT-QA.
