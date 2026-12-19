# GPU decoding and table-aware retrieval

How much does a smaller output projection help an already captured CUDA Graph? Can the retriever recover more annotated evidence by including the paragraph above a table?

The benchmark uses the same 500 multi-step questions from 500 held-out MultiHiertt contexts as the [original experiment](../README.md), with the same split, references, retriever weights, Qwen3-4B model and merged LoRA adapters. These are repeat evaluations on an existing test set. All retrieval settings and decoder choices were made on validation. None of these runs supplies annotated evidence to the model.

## One request at a time

| Hybrid retrieval, batch 1 | Correct answers | Invalid programs | Exact program match vs original | p50 | p95 |
|---|---:|---:|---:|---:|---:|
| Original graph | 186/500 | 2 | 500/500 | 505.4 ms | 836.9 ms |
| Buffered graph with projected vocabulary | 186/500 | 1 | 499/500 | 492.1 ms | 815.1 ms |

Both methods answered exactly the same 186 questions correctly and flagged 278 for review. Projection changed one invalid output into a valid but wrong answer. The projected worker made 8,735 chunk readbacks across 500 questions and never fell back to eager generation. Request p95 dropped 21.8 ms (2.6%). The projected worker returned sooner in 435 of 500 pairs. The 95% paired bootstrap interval for the median difference was −18.0 to −9.2 ms. For p95 it was −31.1 to +1.2 ms, so a tail-latency benefit remains uncertain.

The [original graph](../../report_decode.py) reads a scalar token ID on every decoding step. The buffered version collects two tokens on the GPU and stops at the first end or padding ID, discarding any overshoot. The projected version also creates a smaller output head by selecting **2,709 of 151,936** rows. The [token filter](../../report_vocabulary.py) accepts byte-BPE fragments of operators, constants, digits, punctuation and stop tokens. Prompt prefill still uses the full output head. This is a heuristic vocabulary restriction, not a grammar guarantee. It can alter greedy choices or exclude valid generations. The full head remains in memory.

One validation warm-up preceded a 12-question screen. Both alternatives matched all 12 reference decoder outputs. Median request times were 511.1 ms for the original graph, 524.7 ms with buffering alone and 493.1 ms with buffering and projection. The [runner](../../report_gpu.py) selected the faster alternative retaining validation accuracy. It then alternated the order of the two methods across 500 questions and asserted equal source keys per pair. Online timing includes query encoding, hybrid retrieval and reranking, prompt formatting, tokenization, prefill, greedy decoding, execution, citations and review. It excludes model loading, CUDA Graph capture and building the report index. Each timing brackets the measured work with CUDA synchronization. There is no client queue or concurrent traffic. The 1,536-position cache reserves 128 generated tokens and falls back to eager generation for longer inputs. After interruptions the run resumed at questions 376 and 451 with fresh workers, warm-ups and the original selected decoder. It repeated the validation screen on the first restart only. The second screen also selected projection. The archive contains the original validation IDs and aggregate scores, without individual validation timings. No pair was counted twice. Peak PyTorch allocations for the final process were 8,880.2 MiB with all three decoders resident, including the retrieval models.

[Initial validation](online-initial-selection.json) · [Paired timings and flags](online.json) · [Paired bootstrap summaries](paired.json)

## Keeping a table's context

The original hybrid ranker can return isolated cells without a paragraph specifying their units or scope. The [new policy](../../report_structure.py) finds tables with at least two cells in the top eight. It reserves up to four of those eight slots for paragraphs immediately preceding their table markers. Remaining slots go to the highest-ranked other sources. Documents without markers retain the original ranking.

Nine policies competed on 80 validation questions, optimizing first the count with every annotated source retrieved, then mean recall. The [selected setting](https://github.com/martaforjaz/finqa-report-assistant/commit/50f35e5) increased complete coverage from 38 to 45. On test it increased from **200 to 231 of 500** at a fixed eight-source budget, and mean recall from **72.25% to 74.20%**. Coverage alone does not imply higher answer accuracy.

[Validation selection](selection.json) · [Frozen retrieval comparison](retrieval.json)

## TensorRT-LLM feasibility

There are no TensorRT-LLM performance claims here. The test machine runs native Windows with a CUDA 12.8 PyTorch build. NVIDIA [deprecated native Windows support in v0.18](https://nvidia.github.io/TensorRT-LLM/1.2.0/release-notes.html). The [Linux installation](https://nvidia.github.io/TensorRT-LLM/installation/linux.html) needs a separate runtime. The official [1.0.0 release](https://github.com/NVIDIA/TensorRT-LLM/tree/v1.0.0) NGC Linux amd64 manifest lists 97 compressed layers totaling 28,209,834,406 bytes (26.27 GiB) before extraction, beyond the available storage for a fresh install. Only metadata was queried. Recheck the [support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html) and validate merged checkpoints, output quality and precision on the target runtime before benchmarking.

```sh
docker buildx imagetools inspect --raw nvcr.io/nvidia/tensorrt-llm/release:1.0.0
docker buildx imagetools inspect --raw nvcr.io/nvidia/tensorrt-llm/release@sha256:bd15c775a0d1a165b43021eb1beaa7bd0fc6a61d11af0922ffe6ead2a6e2bd80
```

## Reproduce

Use the [full pipeline and local inputs](../REPRODUCE.md#full-pipeline) first. Run from the repository root. The reference system used an NVIDIA GeForce RTX 5090, PyTorch 2.11.0+cu128 and Transformers 4.57.6. Use the pinned environment for the Transformers cache API. Reproduction writes new archives. Use a separate checkout to preserve the original measurements.

```sh
python report_structure.py
python report_structure.py --test
python report_gpu.py
python report_gpu_intervals.py
python -m unittest -v test_report test_report_gpu
```

To try the new options on the [example](../REPRODUCE.md#ask-a-question), add `--projected` or `--table-context` to the CLI. Both are opt-in. The CLI conservatively assigns a score of zero for review decisions when a newly included paragraph was outside the cross-encoder shortlist. The archive tests run without a GPU and recheck paired IDs, timings and totals. They cannot independently verify wall-clock measurements. The bootstrap resamples matched question IDs using 5,000 draws for online quantiles. Its 95% intervals reflect the sampled questions, not variation across machines or repeated runs.

[PyTorch CUDA Graphs](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)
