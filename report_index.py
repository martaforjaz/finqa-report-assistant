"""Index the report and question text once. No labels enter the encoder."""

import hashlib
import json
import os
import sys

import numpy as np

from report_split import CACHE

os.environ.setdefault("RAYON_NUM_THREADS", "4")
sys.path[:0] = [str(CACHE / "finqa-qwen-deps"), str(CACHE / "finqanet-deps")]
PROMPT = "Represent this sentence for searching relevant passages: "


def items():
    with (CACHE / "report-items.jsonl").open(encoding="utf8") as stream:
        return {x["id"]: x for x in map(json.loads, stream)}


def unique_texts(data):
    texts = {v for x in data.values() for v in x["docs"].values()}
    texts.update(PROMPT + x["question"] for x in data.values())
    return sorted(texts, key=lambda s: (len(s), s))


def index_path(texts):
    key = hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:20]
    return CACHE / f"report-bge-{key}.npy"


def build():
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    texts = unique_texts(items())
    model_dir = CACHE / "finqa-bge"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, dtype=torch.float16).to("cuda").eval()
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float16)
    with torch.inference_mode():
        for start in range(0, len(texts), 512):
            batch = texts[start : start + 512]
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=192, return_tensors="pt"
            ).to("cuda")
            cls = model(**inputs).last_hidden_state[:, 0].float()
            vectors[start : start + len(batch)] = torch.nn.functional.normalize(cls).cpu().numpy()
            if start % 51200 == 0:
                print(start, len(texts), flush=True)
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embeddings")
    np.save(index_path(texts), vectors)


if __name__ == "__main__":
    build()
