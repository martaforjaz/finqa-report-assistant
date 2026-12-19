"""Optional single-user greedy decoder with reusable CUDA kernels and key/value storage."""

from report_generate import extract_program, predict, torch

# isort: split
from transformers import StaticCache


class GraphDecoder:
    """One worker, one request at a time. Never share mutable KV state concurrently."""

    @torch.inference_mode()
    def __init__(self, model, tok, capacity=1536):
        self._capture(model, tok, capacity, 1)

    def _capture(self, model, tok, capacity, batch):
        self.model, self.tok, self.capacity = model, tok, capacity
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.position = torch.zeros(1, dtype=torch.long, device="cuda")
        self.token = torch.zeros((batch, 1), dtype=torch.long, device="cuda")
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

    def _prefill(self, text):
        ids = self.tok(text, return_tensors="pt").input_ids.cuda()
        length = ids.shape[1]
        if length + 128 > self.capacity:
            return False
        first = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        for current, static in zip(first.past_key_values.layers, self.cache.layers):
            static.keys[:, :, :length, :].copy_(current.keys)
            static.values[:, :, :length, :].copy_(current.values)
        self.position.fill_(length)
        self.token.copy_(first.logits.argmax(-1))
        return True

    @torch.inference_mode()
    def __call__(self, text):
        if not self._prefill(text):
            return predict(self.model, self.tok, [text])[0]
        tokens = []
        for j in range(128):
            if j:
                self.graph.replay()
            value = self.token.item()
            if value in (self.tok.eos_token_id, self.tok.pad_token_id):
                break
            tokens.append(value)
        return extract_program(self.tok.decode(tokens, skip_special_tokens=True))


class BufferedGraphDecoder(GraphDecoder):
    """Reduce stop-token synchronizations, optionally narrowing the output projection."""

    @torch.inference_mode()
    def __init__(self, model, tok, capacity=1536, chunk=2, project=False):
        if chunk < 1 or chunk > 128:
            raise ValueError("chunk must be between 1 and 128")
        self.chunk = chunk
        self.scratch = torch.empty(chunk, dtype=torch.long, device="cuda")
        self.allowed = None
        if project:
            from report_vocabulary import ids_for_programs

            self.allowed = torch.tensor(ids_for_programs(tok), device="cuda")
            self.head = model.lm_head.weight.index_select(0, self.allowed)
        self.readbacks = 0
        self.fallback = False
        super().__init__(model, tok, capacity)

    def _step(self):
        if self.allowed is None:
            return super()._step()
        mask = (self.indices <= self.position).view(1, 1, 1, -1)
        hidden = self.model.model(
            input_ids=self.token,
            attention_mask={"full_attention": mask},
            cache_position=self.position,
            past_key_values=self.cache,
            use_cache=True,
        ).last_hidden_state
        index = torch.nn.functional.linear(hidden, self.head).argmax(-1)
        self.token.copy_(self.allowed.index_select(0, index.flatten()).view_as(self.token))
        self.position.add_(1)

    @torch.inference_mode()
    def __call__(self, text):
        from report_vocabulary import truncate_at_stop

        self.readbacks = 0
        self.fallback = not self._prefill(text)
        if self.fallback:
            return predict(self.model, self.tok, [text])[0]
        tokens = []
        for start in range(0, 128, self.chunk):
            n = min(self.chunk, 128 - start)
            for j in range(n):
                if start + j:
                    self.graph.replay()
                self.scratch[j : j + 1].copy_(self.token.view(-1))
            self.readbacks += 1
            chunk, stopped = truncate_at_stop(
                self.scratch[:n].tolist(), (self.tok.eos_token_id, self.tok.pad_token_id)
            )
            tokens.extend(chunk)
            if stopped:
                break
        return extract_program(self.tok.decode(tokens, skip_special_tokens=True))
