"""One request at a time. Receives only token IDs, no answers or source annotations."""

import json
import os
import time
import socket
import socketserver
import traceback
from restriction import ProgramTokens, ALLOWED


def main():
    import torch
    import tensorrt_llm
    from tensorrt_llm.llmapi import LLM, SamplingParams, KvCacheConfig, CudaGraphConfig

    print(
        "TRTLLM",
        tensorrt_llm.__version__,
        torch.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    graph = os.getenv("GRAPH", "1") == "1"
    opt = dict(
        model="/model",
        dtype="bfloat16",
        backend="pytorch",
        max_batch_size=1,
        max_seq_len=1536,
        max_num_tokens=1536,
        skip_tokenizer_init=True,
        kv_cache_config=KvCacheConfig(max_tokens=1792, enable_block_reuse=False),
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1]) if graph else None,
    )
    if os.getenv("ATTN"):
        opt["attn_backend"] = os.environ["ATTN"]
    if os.getenv("NO_OVERLAP") == "1":
        opt["disable_overlap_scheduler"] = True
    print(opt, flush=True)
    llm = LLM(**opt)

    def generate(ids):
        assert (
            isinstance(ids, list)
            and 1 <= len(ids) <= 1408
            and all(type(v) == int and 0 <= v < 151936 for v in ids)
        )
        params = SamplingParams(
            max_tokens=128,
            top_k=1,
            end_id=151645,
            pad_id=151643,
            stop_token_ids=[151643],
            detokenize=False,
            logits_processor=ProgramTokens(),
        )
        response = llm.generate(ids, params, use_tqdm=False)
        tokens = list(map(int, response.outputs[0].token_ids))
        if len(tokens) > 128 or any(t not in ALLOWED for t in tokens[1:]):
            raise ValueError("Invalid output range")
        return tokens

    class Session(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(240)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for i in range(510):
                line = self.rfile.readline(30000)
                if not line:
                    break
                try:
                    t = time.perf_counter()
                    tokens = generate(json.loads(line))
                    ms = 1000 * (time.perf_counter() - t)
                    reply = dict(tokens=tokens, ms=ms)
                    if i % 25 == 0:
                        print(
                            "served",
                            i + 1,
                            "out_tokens",
                            len(tokens),
                            "ms",
                            round(ms, 2),
                            flush=True,
                        )
                except Exception as e:
                    traceback.print_exc()
                    reply = dict(error=str(e)[:500])
                self.wfile.write(json.dumps(reply).encode() + b"\n")

    class TCP(socketserver.TCPServer):
        allow_reuse_address = True

    with TCP(("127.0.0.1", 39471), Session) as service:
        print("FINQA_READY", flush=True)
        service.serve_forever()


if __name__ == "__main__":
    main()
