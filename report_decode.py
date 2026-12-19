"""Optional single-user greedy decoder with reusable CUDA kernels and key/value storage."""

from report_generate import extract_program, predict, torch

# isort: split
from transformers import StaticCache


class GraphDecoder:
    """One worker, one request at a time. Never share mutable KV state concurrently."""

    @torch.inference_mode()
    def __init__(self, model, tok, capacity=1536):
        self.model, self.tok, self.capacity = model, tok, capacity
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.position = torch.zeros(1, dtype=torch.long, device="cuda")
        self.token = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.indices = torch.arange(capacity, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._step()

    def _step(self):
        mask = (self.indices <= self.position).view(1, 1, 1, -1)
        out = self.model(
            input_ids=self.token,
            attention_mask={"full_attention": mask},
            cache_position=self.position,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        self.token.copy_(out.logits.argmax(-1))
        self.position.add_(1)

    @torch.inference_mode()
    def __call__(self, text):
        ids = self.tok(text, return_tensors="pt").input_ids.cuda()
        length = ids.shape[1]
        if length + 128 > self.capacity:
            return predict(self.model, self.tok, [text])[0]
        first = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        for current, static in zip(first.past_key_values.layers, self.cache.layers):
            static.keys[:, :, :length, :].copy_(current.keys)
            static.values[:, :, :length, :].copy_(current.values)
        self.position.fill_(length)
        self.token.copy_(first.logits.argmax(-1))
        tokens = []
        for j in range(128):
            if j:
                self.graph.replay()
            value = self.token.item()
            if value in (self.tok.eos_token_id, self.tok.pad_token_id):
                break
            tokens.append(value)
        return extract_program(self.tok.decode(tokens, skip_special_tokens=True))
