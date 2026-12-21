import json
from pathlib import Path
import torch
from tensorrt_llm.sampling_params import LogitsProcessor

ALLOWED = set(json.loads(Path("/bench/vocabulary.json").read_text()))
assert len(ALLOWED) == 2709 and {151643, 151645} <= ALLOWED
MASKS = {}


class ProgramTokens(LogitsProcessor):
    """Preserve the first full-vocabulary token, then enforce the project vocabulary."""

    def __init__(self):
        self.first = True

    def __call__(self, req_id, logits, token_ids, stream_ptr, client_id):
        if self.first:
            self.first = False
            return
        key = (logits.device, logits.shape[-1])
        if key not in MASKS:
            mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
            mask[torch.tensor(sorted(ALLOWED), device=logits.device)] = False
            MASKS[key] = mask
        logits.masked_fill_(MASKS[key], -torch.inf)
