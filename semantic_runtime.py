"""Prepare a fresh supervised checkpoint and training cache for the semantic verifier."""
import argparse
import hashlib
import json
import random

import candidate_reranker as cr
from candidate_reranker import net


def configure():
    directory = net.ROOT / "semantic-verifier"
    net.OUT = directory
    net.CKPT = net.TMP / "finqa-semantic-base.pt"
    cr.CACHE = net.TMP / "finqa-semantic-train.joblib"
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["base", "cache"])
    stage = parser.parse_args().stage
    directory = configure()
    net.torch.set_num_threads(2)
    net.torch.set_float32_matmul_precision("high")
    net.torch.manual_seed(net.SEED)
    random.seed(net.SEED)
    manifest = directory / "split.json"
    split = json.loads(manifest.read_text(encoding="utf8"))
    reports = [{key.rsplit("/", 1)[0] for key in split[part]} for part in ("train","validation","test")]
    assert not (reports[0] & reports[1] or reports[0] & reports[2] or reports[1] & reports[2])
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    stamp = directory / "generator.json"
    if stage == "base":
        source = cr.sources()
        train = [source[key] for key in split["train"]]
        validation = [net.feature(source[key]) for key in split["validation"]]
        model = net.Bert_model(1,768,.1,net.L,net.P,net.ops,net.const).cuda()
        net.fit_base(model,train,validation)
        stamp.write_text(json.dumps(dict(split_sha256=digest,seed=net.SEED,
                            train_reports=len(reports[0]),validation_reports=len(reports[1]),
                            test_reports=len(reports[2]),gpu=net.torch.cuda.get_device_name()),indent=2))
    else:
        if json.loads(stamp.read_text())["split_sha256"] != digest:
            raise RuntimeError("Supervised checkpoint provenance does not match the split")
        cr.cache_train()

if __name__ == "__main__":
    main()
