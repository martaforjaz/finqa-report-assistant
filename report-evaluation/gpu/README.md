# GPU decoding and table-aware retrieval

How much does a smaller output projection help an already captured CUDA Graph? Can batching improve throughput without losing correct answers? Does adding the paragraph above a table help the model use its cells?

The benchmark uses the same 500 multi-step questions from 500 held-out MultiHiertt contexts as the [original experiment](../README.md), with the same split, references, retriever weights, Qwen3-4B model and merged LoRA adapters. These are repeat evaluations on an existing test set. All retrieval settings and decoder choices were made on validation. None of these runs supplies annotated evidence to the model.

## One request at a time

| Hybrid retrieval, batch 1 | Correct answers | Invalid programs | Exact program match vs original | p50 | p95 |
|---|---:|---:|---:|---:|---:|
| Original graph | 186/500 | 2 | 500/500 | 505.4 ms | 836.9 ms |
| Buffered graph with projected vocabulary | 186/500 | 1 | 499/500 | 492.1 ms | 815.1 ms |

Both methods answered exactly the same 186 questions correctly and flagged 278 for review. Projection changed one invalid output into a valid but wrong answer. The projected worker made 8,735 chunk readbacks across 500 questions and never fell back to eager generation. Request p95 dropped 21.8 ms (2.6%). The projected worker returned sooner in 435 of 500 pairs. The 95% paired bootstrap interval for the median difference was −18.0 to −9.2 ms. For p95 it was −31.1 to +1.2 ms, so a tail-latency benefit remains uncertain.

The [original graph](../../report_decode.py) reads a scalar token ID on every decoding step. The buffered version collects two tokens on the GPU and stops at the first end or padding ID, discarding any overshoot. The projected version also creates a smaller output head by selecting **2,709 of 151,936** rows. The [token filter](../../report_vocabulary.py) accepts byte-BPE fragments of operators, constants, digits, punctuation and stop tokens. Prompt prefill still uses the full output head. The filter limits tokens but cannot enforce grammatical programs. It can alter greedy choices or exclude valid generations. The full head remains in memory.

One validation warm-up preceded a 12-question screen. Both alternatives matched all 12 reference decoder outputs. Median request times were 511.1 ms for the original graph, 524.7 ms with buffering alone and 493.1 ms with buffering and projection. The [runner](../../report_gpu.py) selected the faster alternative retaining validation accuracy. It then alternated the order of the two methods across 500 questions and asserted equal source keys per pair. Online timing includes query encoding, hybrid retrieval and reranking, prompt formatting, tokenization, prefill, greedy decoding, execution, citations and review. It excludes model loading, CUDA Graph capture and building the report index. Each timing brackets the measured work with CUDA synchronization. There is no client queue or concurrent traffic. The 1,536-position cache reserves 128 generated tokens and falls back to eager generation for longer inputs. After interruptions the run resumed at questions 376 and 451 with fresh workers, warm-ups and the original selected decoder. It repeated the validation screen on the first restart only. The second screen also selected projection. The archive contains the original validation IDs and aggregate scores, without individual validation timings. No pair was counted twice. Peak PyTorch allocations for the final process were 8,880.2 MiB with all three decoders resident, including the retrieval models.

[Initial validation](online-initial-selection.json) · [Paired timings and flags](online.json) · [Paired bootstrap summaries](paired.json)

## Throughput on pre-retrieved prompts

| BF16 model, batch 32 | Correct answers | Equivalent formulas | Exact program match vs eager | Questions/s | Batch p95 | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Transformers generate, hybrid | 185/500 | 157/500 | 500/500 | 6.97 | 6333.1 ms | 18740.1 |
| Projected graph, hybrid | 185/500 | 157/500 | 483/500 | 6.11 | 7055.3 ms | 18739.9 |
| Projected graph, table context | 185/500 | 155/500 | 391/500 | 6.43 | 5744.5 ms | 20912.4 |

The projected graph processed 12.4% fewer questions per second than ordinary greedy generation at batch size 32. It gained 0 correct answers and lost 0 with the same hybrid evidence. The single-request median result does not predict batch throughput. No measured batch needed the eager fallback.

The [earlier experiment](../README.md) scored 187 correct answers with a batch size of 48, versus 185 here at 32 and 186 in the live single-request comparison. They use the same question IDs and references. Batch-dependent padding, rounding in BF16, separately computed retrieval scores and changes to decoding can affect individual greedy choices. Compare variants inside each paired run.

The [batch worker](../../report_batch.py) uses one fixed-size graph, a 1,280-position static KV cache, left padding, per-row rotary positions and attention masks. It reads up to four generated tokens per row at a time. Finished rows are ignored through the remaining steps. Each worker owns its mutable state and accepts one batch at a time. Longer prompts fall back to eager generation. The [benchmark](../../report_offline.py) orders requests by baseline prompt character count and rotates implementation order within each batch. It repeats the final prompt to fill the last batch and discards filler outputs. All 16 batch times include padded work. Each mode had one warm-up batch from validation.

**Timing boundary:** tokenization through extracted programs, excluding retrieval, formatting, model loading, graph capture and verification. Inputs use saved hybrid rankings. This is an offline generation benchmark. Batch p95 measures the time until the whole batch returns. It cannot be compared with request p95 above. GPU allocations in this run include the graph even when the eager model executes. Rounded reference answers and [formula equivalence](../../report_audit.py) are scored after timing. Equal formulas count only when their numeric values are correct. Padding, reduction order and vocabulary restriction can change outputs near ties.

[Per-batch timings and per-question outcome flags](batch-bf16-test.json) · [Bootstrap code](../../report_gpu_intervals.py)

## Keeping a table's context

The original hybrid ranker can return isolated cells without a paragraph specifying their units or scope. The [new policy](../../report_structure.py) finds tables with at least two cells in the top eight. It reserves up to four of those eight slots for paragraphs immediately preceding their table markers. Remaining slots go to the highest-ranked other sources. Documents without markers retain the original ranking.

Nine policies competed on 80 validation questions, optimizing first the count with every annotated source retrieved, then mean recall. The [selected setting](https://github.com/martaforjaz/finqa-report-assistant/commit/50f35e5) increased complete coverage from 38 to 45. On test it increased from **200 to 231 of 500** at a fixed eight-source budget, and mean recall from **72.25% to 74.20%**. Of these changes, 43 questions gained complete evidence and 12 lost it. The paired 95% interval for the coverage difference was 3.4 to 9 percentage points.

Holding the batch decoder fixed, the table-aware policy gained 7 correct answers and lost 7. The paired interval for the difference in answer accuracy was -1.4 to 1.4 percentage points. The experiment supports better coverage, but it does not establish an answer-accuracy gain.

[Validation selection](selection.json) · [Frozen retrieval comparison](retrieval.json)

## FP8 and INT8 experiment

| Validation, batch 32 | Correct answers | Equivalent formulas | Exact program match vs BF16 | Questions/s | Before capture, MiB | Peak, MiB |
|---|---:|---:|---:|---:|---:|---:|
| [BF16](precision-bf16-validation.json) | 29/80 | 20/80 | 80/80 | 5.324 | 7734.5 | 18649.5 |
| [FP8](precision-fp8-validation.json) | 29/80 | 20/80 | 63/80 | 5.185 | 5142.1 | 16936.7 |
| [INT8](precision-int8-validation.json) | 28/80 | 19/80 | 59/80 | 4.791 | 5145 | 17873.5 |

Quantizing **2,689,597,440 MLP weights** to FP8 cut PyTorch allocations before graph capture by **33.5%** and the measured inference peak by **9.2%**. FP8 gained one correct answer and lost one. Its 17 changed programs and two invalid outputs make the equal aggregate answer count a limited result. INT8 lost one correct answer. Neither variant improved throughput in this short screen, so both remain validation-only experiments. Memory measurements exclude conversion and graph capture peaks.

[Experimental MLP kernels](../../report_precision.py) replace the bias-free gate, up and down projections after both adapter merges. Attention, residuals, embeddings, output projection and KV cache stay BF16. FP8 uses dynamic per-tensor E4M3FN scaling and PyTorch's private `_scaled_mm` operation. INT8 uses dynamic per-token input scales and per-output-channel weight scales with `_int_mm` and a separate INT32-to-BF16 reconstruction. Temporary float buffers, reductions and conversions can offset the smaller weight footprint. No weight calibration, retraining or fused dequantization kernel was used. These exploratory runs use different fresh processes with three validation batches each, including one padded batch. They are unsuitable for robust p95 estimates. PyTorch allocated memory excludes driver and non-PyTorch allocations.

### TensorRT-LLM feasibility

There are no TensorRT-LLM performance claims here. The test machine runs native Windows with a CUDA 12.8 PyTorch build. NVIDIA [deprecated native Windows support in v0.18](https://nvidia.github.io/TensorRT-LLM/1.2.0/release-notes.html). The [Linux installation](https://nvidia.github.io/TensorRT-LLM/installation/linux.html) needs a separate runtime. The official [1.0.0 release](https://github.com/NVIDIA/TensorRT-LLM/tree/v1.0.0) NGC Linux amd64 manifest lists 97 compressed layers totaling 28,209,834,406 bytes (26.27 GiB) before extraction, beyond the available storage for a fresh install. Only metadata was queried. Recheck the [support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) and validate merged checkpoints, output quality and precision on the target runtime before benchmarking.

```sh
docker buildx imagetools inspect --raw nvcr.io/nvidia/tensorrt-llm/release:1.0.0
docker buildx imagetools inspect --raw nvcr.io/nvidia/tensorrt-llm/release@sha256:bd15c775a0d1a165b43021eb1beaa7bd0fc6a61d11af0922ffe6ead2a6e2bd80
```

## Reproduce

Use the [full pipeline and local inputs](../REPRODUCE.md#full-pipeline) first. Run from the repository root. The reference system used an NVIDIA GeForce RTX 5090, PyTorch 2.11.0+cu128 and Transformers 4.57.6. Use the pinned environment, particularly for the private PyTorch 8-bit operators and Transformers cache API. Reproduction writes new archives. Use a separate checkout to preserve the original measurements.

```sh
python report_structure.py
python report_structure.py --test
python report_gpu.py
python report_offline.py --part test --size 32
python report_offline.py --part validation --size 32 --graph-only --precision bf16
python report_offline.py --part validation --size 32 --graph-only --precision fp8
python report_offline.py --part validation --size 32 --graph-only --precision int8
python report_gpu_intervals.py
python -m unittest -v test_report test_report_gpu
```

To try the new options on the [example](../REPRODUCE.md#ask-a-question), add `--projected` or `--table-context` to the CLI. Both are opt-in. The CLI conservatively assigns a score of zero for review decisions when a newly included paragraph was outside the cross-encoder shortlist. The archive tests run without a GPU and recheck paired IDs, timings, program hash agreement and totals. They cannot independently execute generated formulas from hashes or verify wall-clock measurements. The bootstrap resamples matched question IDs, using 5,000 draws for online quantiles and 10,000 for changes in proportions. Its 95% intervals reflect the sampled questions, not variation across machines or repeated runs.

[PyTorch CUDA Graphs](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs) · [NVIDIA cuBLAS precision and scaling](https://docs.nvidia.com/cuda/cublas/index.html)
