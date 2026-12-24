# Reproducing the report experiment

Run from the repository root. The experiment stores local inputs, embeddings and weights in `../tmp`. The checked-in records contain IDs, formulas, source pointers, scores and timings. They omit report texts and weights.

## Verify the archive without a GPU

1. Run `python -m unittest -v test_report test_report_gpu test_evidence_router` and `python report-evaluation/gpu/tensorrt-llm/verify.py` with Python 3.11. These checks use only the standard library and cover the stored predictions, arithmetic, split IDs, source selection, paired timings and memory figures.
2. Download [MultiHiertt train.json and dev.json](https://huggingface.co/datasets/yilunzhao/MultiHiertt/tree/f18473da528dede3d9ce2274366d9ee8102ea0fd/multihiertt_data) into `../tmp` as `multihiertt-train.json` and `multihiertt-dev.json`. Use the original bytes. [split.json](split.json) records both SHA-256 values.
3. Run `python report_replay.py`. It checks the file hashes, reconstructs the retrieved evidence, re-executes every archived main comparison against the original answers and checks citations, review decisions and retrieval metrics. It does not need the original weights or the FinQA evaluator. To recompute symbolic equivalence, follow the full audit below.

## Full pipeline

The reference machine used Python 3.11, CUDA PyTorch 2.11.0+cu128, transformers 4.57.6, PEFT 0.17.1, scikit-learn 1.9.1, NumPy 2.4.6, joblib 1.6.0 and SymPy 1.14.0. Install compatible versions of these packages plus accelerate, threadpoolctl and tqdm in an isolated environment. Use a CUDA device with BF16 support. The measured GPU was a 32 GB RTX 5090. Reduce batch sizes if needed. GPU precision and padding can affect greedy predictions near ties.

Additional inputs under `../tmp` follow the layout used by the [earlier transfer study](../lora-transfer/README.md).

| Local path | Source |
|---|---|
| `finqa-source/` | [FinQA checkout](https://github.com/czyssrs/FinQA) including dataset and code/evaluate |
| `tatqa_dataset_{train,dev,test_gold}.json` | [TAT-QA releases](https://github.com/NExTplusplus/TAT-QA/tree/870accc41953dcde885aabeb963d94aabdc0fbc3/dataset_raw) for the earlier-content filter |
| `finqa-bge/` | [BGE small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), tokenizer, configuration and safetensors |
| `finqa-qwen4b/` | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) |
| `finqa-qwen-adapter/` | [Tanatas298's FinQA LoRA](https://huggingface.co/Tanatas298/qwen3-4b-finqa-lora/tree/6e5e8ee0981257b556bd881037aecfd9ff97e497) |
| `finqa-lora-public/src/` | [Original FinQA prompt, example class and parser](https://github.com/Tanatas298/finqa-lora/tree/76f561d245ecf3aa5b7adb2b136c8e6f8b339dcf/src) |

Use a fresh checkout and an empty work cache with the listed inputs. These commands regenerate the files under `report-evaluation/`. The ranking model is loaded with joblib. Only use files you have generated locally.

```bash
python report_split.py
python report_index.py
python report_rank.py
python report_cross.py
python report_train.py
python report_generate.py validation --arms bm25 oracle --batch-size 32
python report_generate.py test --arms bm25 oracle --batch-size 48
python report_generate.py both --arms combined --batch-size 48
python report_generate.py both --adapted --arms combined oracle --batch-size 48
python report_audit.py validation
python report_audit.py test
python report_ask.py --benchmark
python report_expand.py
python report_replay.py
python -m unittest -v test_report
```

The split predates training in [commit 64ee012](https://github.com/martaforjaz/finqa-report-assistant/commit/64ee012). The two final MultiHiertt files are generated locally from the original sources. The evaluator checks numerical answers rounded to five decimals. The symbolic check additionally uses FinQA's `equal_program` after canonicalizing decimal formatting. Distinct strings for derived constants can cause conservative rejections. An identical answer by itself is never counted as an equivalent formula.

## Ask a question

After training, the CLI accepts a report containing `table_description` (keys in table-row-column format) and `paragraphs`. It does not require a reference answer or evidence annotations. For example, save the following invented report as `example.json`.

```json
{
  "table_description": {
    "0-1-1": "Table 0 shows revenue of 2023 is $1,000 .",
    "0-1-2": "Table 0 shows revenue of 2024 is $1,250 ."
  },
  "paragraphs": ["Both years are reported in the same currency."]
}
```

```bash
python report_ask.py --report example.json --question "What was the percentage change in revenue from 2023 to 2024?"
```

The reference calculation is `subtract(1250, 1000), divide(#0, 1000)`, which gives 0.25. The response includes intermediate values, retrieved facts, candidate citations for each literal, and a review flag. Multiple possible sources, missing operands, invalid programs and low ranking scores warrant review. The optional `--fast` decoder reuses CUDA state in a single worker. Use a separate instance per concurrent caller.

To try [grouped evidence selection](evidence-followup/README.md), add `--bundles` to the command above. This opt-in mode can replace the proposed calculation. Compare the returned `proposed` and `program` fields and inspect the `changed` flag to see when this happens.
