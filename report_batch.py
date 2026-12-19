"""One fixed-size CUDA Graph per worker with per-row padding and rotary positions."""

from report_decode import GraphDecoder
from report_generate import extract_program, predict, torch
from report_vocabulary import ids_for_programs, truncate_at_stop


class BatchGraphDecoder(GraphDecoder):
    """Fixed-size batches of left-padded prompts. Do not share mutable KV state across threads."""

    @torch.inference_mode()
    def __init__(self, model, tok, batch=16, capacity=1536, chunk=4, project=False):
        if batch < 1 or not 1 <= chunk <= 128 or capacity < 129:
            raise ValueError("Expected a positive batch, valid chunk and room for 128 new tokens")
        if tok.padding_side != "left":
            raise ValueError("The decoder requires a left-padding tokenizer")
        self.batch = batch
        self.chunk = chunk
        self.left = torch.zeros((batch, 1), dtype=torch.long, device="cuda")
        self.scratch = torch.empty((chunk, batch), dtype=torch.long, device="cuda")
        self.allowed = None
        if project:
            self.allowed = torch.tensor(ids_for_programs(tok), device="cuda")
            self.head = model.lm_head.weight.index_select(0, self.allowed)
        self._capture(model, tok, capacity, batch)

    def _step(self):
        live = (self.indices >= self.left) & (self.indices <= self.position)
        hidden = self.model.model(
            input_ids=self.token,
            attention_mask={"full_attention": live[:, None, None, :]},
            cache_position=self.position,
            position_ids=self.position - self.left,
            past_key_values=self.cache,
            use_cache=True,
        ).last_hidden_state
        if self.allowed is None:
            self.token.copy_(self.model.lm_head(hidden).argmax(-1))
        else:
            index = torch.nn.functional.linear(hidden, self.head).argmax(-1)
            self.token.copy_(self.allowed.index_select(0, index.flatten()).view_as(self.token))
        self.position.add_(1)

    @torch.inference_mode()
    def __call__(self, prompts):
        n = len(prompts)
        if not 1 <= n <= self.batch:
            raise ValueError("Batch length must fit the captured graph")
        padded = list(prompts) + [prompts[-1]] * (self.batch - n)
        packed = self.tok(padded, padding=True, return_tensors="pt").to("cuda")
        mask = packed.attention_mask
        length = mask.shape[1]
        self.fallback = length + 128 > self.capacity
        if self.fallback:
            return predict(self.model, self.tok, prompts)
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        first = self.model(**packed, position_ids=positions, use_cache=True, logits_to_keep=1)
        for current, static in zip(first.past_key_values.layers, self.cache.layers):
            static.keys[:, :, :length, :].copy_(current.keys)
            static.values[:, :, :length, :].copy_(current.values)
        self.position.fill_(length)
        self.left.copy_(length - mask.sum(-1, keepdim=True))
        self.token.copy_(first.logits.argmax(-1))
        del first
        stop = (self.tok.eos_token_id, self.tok.pad_token_id)
        sequences = [[] for _ in range(n)]
        finished = [False] * n
        for start in range(0, 128, self.chunk):
            width = min(self.chunk, 128 - start)
            for j in range(width):
                if start or j:
                    self.graph.replay()
                self.scratch[j].copy_(self.token[:, 0])
            host = self.scratch[:width, :n].t().contiguous().tolist()
            for i, tokens in enumerate(host):
                if not finished[i]:
                    tokens, finished[i] = truncate_at_stop(tokens, stop)
                    sequences[i].extend(tokens)
            if all(finished):
                break
        return [
            extract_program(x) for x in self.tok.batch_decode(sequences, skip_special_tokens=True)
        ]
