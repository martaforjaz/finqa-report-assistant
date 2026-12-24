# Searching for missing operands before answering

The experiment keeps the existing Qwen3-4B adapters and both learned rankers fixed. It tests an optional source selection and arithmetic verification policy on **124 additional MultiHiertt questions**. The original system remains the default.

| Same 124 requests | Original | With grouped evidence |
| --- | ---: | ---: |
| Correct final answer | 50 (40.3%) | 53 (42.7%) |
| Correct answer and equivalent program | 48 | 49 |
| All annotated sources among up to eight facts | 68 | 74 |
| Wrong answer, at least one annotated source missing | 45 | 44 |
| Wrong answer despite complete annotated sources | 29 | 27 |
| Invalid program | 0 | 0 |
| Marked for review | 56 | 57 |
| Median latency | 443.65 ms | 443.78 ms |
| p95 latency | 684.80 ms | 668.12 ms |

The new policy fixed six previous errors and introduced three. This difference is inconclusive (exact two-sided paired test, p = 0.508), and falls short of 50% accuracy. Relative changes improved from 22/52 to 25/52, totals declined from 17/49 to 15/49 and compound products improved from 9/14 to 10/14. The remaining nine cases span four families. Missing a source is diagnostic, and does not establish what caused an individual error. Correct answers include cases flagged for review.

## What changed

1. The existing retriever scores table cells and paragraphs using embeddings, lexical features and a learned ranker. A cross-encoder then rescores the first 40.
2. A second search over the full report looks for missing periods, related cells in the same table and explicitly named operands. Up to 16 candidates are returned. Existing cross-encoder scores are reused. New candidates get a batched score. There were 18 nonempty expansions, 17 reaching beyond the original shortlist. The reranker reserves room for groups of related cells and nearby table context. It passes at most eight facts to the same decoder.
3. The verifier executes only allowlisted arithmetic and links amounts to source IDs. It flags inconsistent operations and can replace a program for a recognized sum, growth rate or forecast when the alternative uses a complete, unambiguous set of selected numeric inputs. It does not prove that a source, sign, unit or interpretation is correct. It rewrote four programs, fixing two answers and losing two. This rules out attributing the net accuracy gain to arithmetic correction alone. For instance, a question about a sum of loans and other amounts produced a wrong replacement when the sign interpretation changed.

## Exposure and timing

The [cohort](cohort.json) was fixed before inference. Input question IDs, normalized questions and full sets of tables differ from the prior MultiHiertt training, validation and evaluation examples. The filter also excludes identical normalized questions from the earlier FinQA and TAT-QA files. It blocks repeated informative numeric rows, long numeric paragraphs and substantial tables against MultiHiertt training and within the new sample. It uses the existing eligibility checks for executable, consistent multi-step programs. This is a selected sample. The earlier validation and evaluation material informed development and can share excerpts with these reports.

In 93 cases, the row or paragraph fingerprints also matched earlier FinQA or TAT-QA material. On the **31 without those matches**, complete coverage rose from 15 to 16, but correct answers fell from 10 to 9. These checks cannot exclude overlap at the company, filing, or pretraining level. Do not treat the cohort as 124 wholly unseen reports or pool it with the earlier 500.

Each question was run once per mode in alternating order, after two warm-up examples per mode. A single local RTX 5090 performed the calls with one shared, prebuilt document index per question. Timings include encoding the query, selecting sources, generation and verification, with GPU synchronization. They exclude report indexing, model loading and offline answer scoring. The host was shared. A small change in p95 may be noise. PEFT reported ignored adapter metadata keys and an existing adapter configuration on sequential adapter loading. Both modes shared the same loaded model.

## Reproduction

See the [model and data setup](../REPRODUCE.md). Run the following from the repository root. The first command checks the saved records without models. The second recreates the locked cohort and the local input cache. The third replays source attribution, answer values, symbolic comparisons and paired statistics without GPU inference.

```sh
python -m unittest test_report test_report_gpu test_evidence_router
python followup_split.py
python followup_audit.py
```

To regenerate the results in a separate checkout with the same model cache, run `python followup_run.py`. This overwrites the timing and prediction archive in that checkout. The optional `--validation 40` uses the older validation questions and a separate cache. For interactive use add `--bundles` to `python report_ask.py --report report.json --question "What was the percentage change in net sales from 2022 to 2023?" --projected`.

[Run configuration](config.json) · [Paired predictions](predictions.json) · [Detailed counts](summary.json) · [Routing rules](../../evidence_router.py)
