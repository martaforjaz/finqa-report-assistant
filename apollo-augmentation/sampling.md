# Multi-step financial questions

The models in this experiment trained and selected their settings on FinQA. We used the official TAT-QA **training** partition exclusively for evaluation. The project had previously evaluated parts of the TAT-QA development and test partitions. The new sample was selected before scoring either generator. Source tables, questions and local conversions stay in the data cache. The public manifests record the IDs and sampling decisions. The authors make TAT-QA available for non-commercial use. [TAT-QA paper](https://aclanthology.org/2021.acl-long.254/) · [Source release](https://github.com/NExTplusplus/TAT-QA/tree/870accc41953dcde885aabeb963d94aabdc0fbc3)

## Primary and confirmation samples

We examined arithmetic questions answerable from the table, with a non-percentage output in the displayed units. We required two or more binary arithmetic operations in the human-authored derivation, a unique source row for each input value, and executable agreement with the released numeric answer. All inference arms receive the question and the relevant rows, including column headings. The reference derivation is used for scoring. TAT-QA's training release supplies a derivation but no annotations of operand cell coordinates. The rows in this test were recovered from each derivation before inference.

We checked every candidate against the complete public FinQA, TAT-QA development and TAT-QA test partitions. We excluded duplicate normalized questions, duplicate table IDs, exact normalized tables, shared labeled rows with at least two numeric cells, and identical normalized passages of at least 15 words. We applied the same table and passage checks and excluded repeated question wording across the new primary and confirmation sets. TAT-QA has table identifiers but no reliable issuer and report-year identifiers. The checks establish separation of tables and detected duplicate contents. Closely related reports from the same issuer remain possible.

Of 2,229 table arithmetic questions with a non-percentage output, 446 met the eligibility criteria on 338 tables before within-sample de-duplication. A fixed-seed ordering of tables yielded 120 distinct questions and tables in the primary sample. The remaining eligible, mutually disjoint tables supplied 189 further questions. The human derivations contain 250 two-step, 35 three-step, nine four-step, 14 five-step and one nine-step program across both samples. The nine-step reference was retained even though it exceeds the generator's usual decoding budget. [Primary IDs](new-multistep.json) · [Confirmation IDs](new-confirmation.json)

Arithmetic means account for 104 of 120 primary questions and 160 of 189 confirmation questions. We classified a reference as a simple arithmetic mean when it summed source terms, then divided by a constant equal to the number of terms. The remaining 45 questions provide a separate check on other calculations. Of all 309 questions, 256 draw their operands from a single supplied row. [Per-question categories and evidence row counts](reference-families.json)

## Percentage-change challenge

A supplementary set covers a different calculation on 120 additional tables. We required an explicit change question and a human derivation of the form `(A-B)/A`, `(A-B)/B` or `A/B-1`. Both source values must be distinct and each must identify exactly one table cell. Every variant performs two genuine arithmetic operations before conversion to a displayed percentage. The exclusions cover the earlier datasets and all 309 non-percentage tables, including all question wording on those tables. There were 492 eligible questions on 426 tables before sampling. The sample contains 38 negative changes and 82 positive changes. [Challenge IDs](new-percentage-change.json)

For this challenge the primary numeric target is the exact decimal ratio calculated from the human formula, rounded to five decimal places by the FinQA executor. For example, a change of −0.17431 corresponds to −17.43% on display. Before inclusion we require both the exact ratio and the five-decimal reference, multiplied by 100 and rounded to two decimal places, to match the released signed percentage. A model can match the displayed percentage while missing the strict value or formula. This challenge is separate from the non-percentage sets. [Sampling code](../apollo_eval_split.py) · [Percentage conversion](../apollo_percent_split.py)

## Reproduce

Prepare FinQA and the pinned TAT-QA development and test files following the [previous experiment](../grounded-ranking/new/README.md). From the repository root, fetch the pinned TAT-QA training file and run both scripts.

```sh
python -c "from urllib.request import urlretrieve; from apollo_eval_split import URL, SOURCE; urlretrieve(URL, SOURCE)"
python apollo_eval_split.py
python apollo_percent_split.py
```
