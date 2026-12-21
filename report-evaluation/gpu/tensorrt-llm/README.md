# TensorRT-LLM on financial question answering

On one RTX 5090, switching the generator to TensorRT-LLM cut p95 request latency by **48.3%** on 500 multi-step MultiHiertt questions. The change cost **one correct answer** and approximately **275 MiB** of extra peak GPU memory.

| Single request, BF16 | Correct | Invalid | Median | p95 | Peak GPU memory above idle |
|---|---:|---:|---:|---:|---:|
| Projected CUDA Graph | 186/500 | 1 | 485.2 ms | 799.3 ms | 10,609 MiB |
| TensorRT-LLM 1.0.0 | 185/500 | 2 | 257.7 ms | 413.6 ms | 10,884 MiB |

The two systems returned identical programs on **477/500** questions. They both answered 183 correctly. TensorRT-LLM gained 2 and lost 3. It returned sooner in 499 pairs. The 95% paired bootstrap interval for the p95 difference was -417.5 to -364.2 ms (TensorRT-LLM minus reference, 10,000 resamples of question IDs). This interval describes variation across questions in this run. It does not capture machine-to-machine or run-to-run variability.

## What changed

Both arms used the [same 500 IDs](../../split.json), the existing hybrid ranker with eight sources per question, the same Qwen3-4B weights with both LoRA adapters merged, and the same numeric verifier. The reports were held out during training and have been used in earlier tests. No annotated evidence was provided to the generator. The SHA-256 fingerprints of the prompts and ordered evidence matched for all 500 pairs.

The [reference](../../../report_decode.py) uses a buffered CUDA Graph on native Windows. TensorRT-LLM used the [PyTorch backend](https://github.com/NVIDIA/TensorRT-LLM/tree/v1.0.0/tensorrt_llm/_torch) with TRTLLM attention, CUDA Graphs, one GPU and one worker process in a network-isolated Linux container under WSL2. No standalone TensorRT engine was built. Both arms used greedy decoding with at most 128 new tokens. After an unrestricted first token, the reference projects 2,709 rows of the output head. The TensorRT-LLM [callback](service/restriction.py) masks logits outside the same set. End and padding tokens stop generation. Numeric rounding and kernel differences can change individual greedy choices.

This compares **two deployed configurations**. The generator's runtime, PyTorch version, operating system and communication path all changed. Retrieval and verification stayed on the same Windows host (PyTorch 2.11.0+cu128, Transformers 4.57.6). These are the host versions in the row summaries. The [Linux packages](installed.txt) include PyTorch 2.7.1+cu128, Transformers 4.53.1 and TensorRT 10.11.0.33. Both used the same GeForce RTX 5090, Windows driver 581.95.

## Timing and memory

Each arm warmed up on the first five validation examples. The timer covers one question at a time from query encoding through source retrieval, reranking, prompt rendering, tokenization, generation, program execution, citations and review. It includes local communication with the TensorRT-LLM worker. Model loading, CUDA Graph capture, report indexing and scoring against the answer key are outside the timed request. Both arms synchronize the host GPU before and after each timed request.

The host sampled total device memory through NVML during the 500 requests, including indexing between requests. A background sampler waited 20 ms between readings, with additional readings after each request. The figures subtract median idle usage measured before loading either configuration. Total observed peaks were 12,214 and 12,506 MiB, with idle levels of 1,605 and 1,621 MiB respectively. This includes GPU allocations from other desktop activity and may miss short peaks. PyTorch's allocator in the Windows process cannot see all of the Linux worker's memory.

A first reference run overlapped with package installation and yielded 186/500 at 823.7 ms p95. The main table uses a fresh reference run after installation and after stopping the TensorRT-LLM service. The [earlier 815.1 ms](../online.json) came from the prior experiment. Results were evaluated sequentially. No parameters were selected from the test answers.

## Check the records

From this folder, run `python verify.py` with the standard library. It checks the split, paired inputs, counts, percentiles and reported memory arithmetic. To recompute the [summary and intervals](comparison.json), run `python compare.py` with NumPy. Fingerprints allow comparison without publishing financial text, weights or prompts. They cannot independently replay the generated programs or prove elapsed times.

- [Reference requests](projected.jsonl) and [summary](projected-summary.json)
- [TensorRT-LLM requests](trt.jsonl) and [summary](trt-summary.json)
- [Initial reference during setup](reference-during-setup-summary.json)

## Repeat on a compatible Windows host

Prepare the [existing model, adapters and retrieval data](../../REPRODUCE.md) with a Windows CUDA PyTorch installation and Docker Desktop with Linux GPU support. The original machine uses a sibling `tmp` directory and the packages in `tmp/finqa-qwen-deps`. The runtime requires Docker volume subpaths. The GPU performance counters can stay restricted.

On a **fresh setup**, the following PowerShell commands create a Linux environment in a dedicated Docker volume. The install script uses the pinned wheels and version list from this experiment. The original installation used staged downloads. These condensed rebuild commands are provided for reproduction.

```powershell
docker build -t finqa-trt-base:cu128 .
docker volume create finqa-trt-uv
docker run --rm --mount "type=volume,src=finqa-trt-uv,dst=/cache" --mount "type=bind,src=$($PWD.Path),dst=/work,readonly" finqa-trt-base:cu128 /work/install.sh
```

With the environment installed, run `./run.ps1` from this directory. It writes results to a timestamped folder under `tmp/finqa-trt-bench`, leaves the archived measurements untouched and stops the service when done. This helper runs the reference first. A first export creates a local BF16 checkpoint of about 7.5 GiB. Use a fresh checkpoint directory if the adapters change. The container receives the checkpoint and the service folder read-only. Neither inference nor verification needs an external API.
