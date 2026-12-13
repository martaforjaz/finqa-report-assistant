# Choosing FinQANet operands with GRPO

Starting from the same supervised FinQANet checkpoint, the operand adapter corrected six numeric answers and lost five on 120 held-out financial reports. Its best validation score was 56/120, compared with 62/120 for the supervised model. These results support retaining the supervised decoder as the reference.

| On the same 120 test questions | Supervised decoder | With operand GRPO |
|---|---:|---:|
| Correct numeric answer | 45 | 46 |
| Incorrect operands with matching operation sequence | 23 | 22 |
| Reversal of operand order | 5 | 6 |
| p95 latency per question | 44.3 ms | 48.2 ms |

The [paired audit](audit.jsonl) records the predicted program, official reference program, executed result, error category and three timing measurements per model and question. The [summary](summary.json) includes the full set of mutually exclusive categories and the cases gained and lost. Two programs can reach the same number through different computations.

## Reproduce

Run the commands from the repository root. The experiment used Python 3.11, PyTorch 2.11.0 with CUDA 12.8, Transformers 4.48.3 and one RTX 5090. Install a CUDA build of PyTorch compatible with your GPU, then install the remaining dependencies and download the upstream dataset, generator and pretrained encoder.

```sh
python -m pip install "transformers==4.48.3" scikit-learn numpy requests six sympy tqdm
git clone https://github.com/czyssrs/FinQA.git ../tmp/finqa-source
git -C ../tmp/finqa-source checkout 0f16e2867befa6840783e58be38c9efb9229d742
python -c "from huggingface_hub import snapshot_download; snapshot_download('google-bert/bert-base-uncased', allow_patterns=['config.json', 'model.safetensors', 'vocab.txt'], local_dir='../tmp/finqanet-bert')"
python operand_grpo_experiment.py base
python operand_grpo_experiment.py grpo
python operand_grpo_experiment.py test
python operand_grpo_audit.py operand-grpo/predictions.jsonl
```

The recorded encoder weights had SHA-256 `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`. The scripts write model checkpoints under `../tmp` and regenerate results in this directory. To verify the recorded numeric scores without retraining, run the audit command with the upstream dataset, evaluator and its Python dependencies installed.

## What was measured

- **Split.** The [frozen IDs](split.json) define a custom report-level evaluation. A report is an issuer/year pair. Train, validation and test used 519, 120 and 120 different reports respectively. Each test question came from a different report, and the split excluded reports previously evaluated by this project from the test pool. The test reports belonged to FinQA's official training partition, so both arms used a fresh model retrained from BERT with those reports held out. Use the frozen IDs to reproduce the published comparison.
- **Training.** Of 4,453 training questions, the official supervised feature converter produced usable training features for 4,301. Both arms used the same gold evidence rows, frozen supervised checkpoint and decoder correction for repeated numbers and percentage-change denominators. Only the GRPO arm trained a rank-16 residual operand scorer. It sampled eight programs per question for 1,536 training questions, rewarded correct execution and chose its checkpoint on validation. The base generator parameters stayed frozen during GRPO.
- **Scoring and timing.** The official FinQA evaluator executed predicted programs. Numeric answers were compared at five decimal places. GPU timing started before evidence preparation and tokenization and ended after decoding and program execution. After warm-up, each input ran individually three times per arm with shuffled order. The p95 is the linearly interpolated 95th percentile of the 120 per-question median times. Hardware and software versions affect latency.
- **Scope.** All questions had numeric answers and annotated evidence. Accuracy therefore describes program generation conditional on supplied evidence. Document retrieval, mixed or unidentifiable failure causes and differences between financial reports limit broader conclusions.

## Attribution

This experiment uses the FinQA dataset, generator and evaluator by Zhiyu Chen and colleagues. The rollout implementation follows their published decoder. [FinQA paper](https://arxiv.org/abs/2109.00122) · [Upstream code and license](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742)

MIT License

Copyright (c) 2021 Zhiyu Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
