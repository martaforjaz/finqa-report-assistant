"""Benchmark on Windows with identical native retrieval and verification for both engines."""

import os
import sys
import ctypes as c
import time
import json
import threading
import statistics
import hashlib
import subprocess
from pathlib import Path

project = Path(__file__).resolve().parents[3]
R = project.parent / "tmp" / "finqa-trt-bench"
R.mkdir(parents=True, exist_ok=True)
output = Path(os.getenv("FINQA_OUTPUT", R))
sys.path.insert(0, str(project))
os.environ.update(
    HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2"
)


class Memory(c.Structure):
    _fields_ = [(n, c.c_ulonglong) for n in ("total", "free", "used")]


nv = c.WinDLL("nvml.dll")
dev = c.c_void_p()
if nv.nvmlInit_v2() != 0 or nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(dev)) != 0:
    raise RuntimeError("Could not initialize NVML for GPU 0")


def used():
    m = Memory()
    if nv.nvmlDeviceGetMemoryInfo(dev, c.byref(m)) != 0:
        raise RuntimeError("Could not sample GPU memory")
    return m.used / 2**20


def idle():
    a = []
    for _ in range(40):
        a.append(used())
        time.sleep(0.025)
    return statistics.median(a)


mode = sys.argv[1]
if mode == "idle":
    print(idle())
    sys.exit()
base = idle() if mode == "projected" else float(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else mode
print("idle", base, "mode", mode, tag, flush=True)
import report_ask as app
import report_generate as gen
import transformers
import torch
import numpy as np
import threadpoolctl
from report_vocabulary import ids_for_programs
from report_decode import BufferedGraphDecoder
from report_split import load, OUT


def sha(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()


def export(worker):
    p = R / "merged"
    p.mkdir(exist_ok=True)
    worker.llm.save_pretrained(p, safe_serialization=True, max_shard_size="4GB")
    worker.tok.save_pretrained(p)
    config = json.loads((p / "config.json").read_bytes())
    config["torch_dtype"] = "bfloat16"
    (p / "config.json").write_text(json.dumps(config, indent=2))
    (R / "vocabulary.json").write_text(
        json.dumps(list(map(int, ids_for_programs(worker.tok))))
    )
    print("exported merged checkpoint", flush=True)


class TRT:
    def __init__(self, tok):
        self.tok = tok
        self.proc = subprocess.Popen(
            [
                "docker",
                "exec",
                "-i",
                "finqa-trt-online",
                "/usr/bin/python3",
                "-u",
                "/bench/relay.py",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def __call__(self, text):
        ids = self.tok(text).input_ids
        self.proc.stdin.write(json.dumps(ids).encode() + b"\n")
        self.proc.stdin.flush()
        row = json.loads(self.proc.stdout.readline())
        if "error" in row:
            raise RuntimeError(row)
        self.nout = len(row["tokens"])
        self.core = row["ms"]
        return gen.extract_program(
            self.tok.decode(row["tokens"], skip_special_tokens=True)
        )


class Trace:
    def __init__(self, decode):
        self.dec = decode

    def __call__(self, text):
        self.text = text
        t = time.perf_counter()
        program = self.dec(text)
        self.ms = (time.perf_counter() - t) * 1000
        return program


def run():
    split = load(OUT / "split.json")
    ids = split["test"]
    assert len(set(ids)) == len(ids) == 500
    ref = load(OUT / "gpu/online.json")["requests"]
    assert [r["id"] for r in ref] == ids
    data = app.items()
    if mode == "trt":
        torch.set_num_threads(2)
        app.model_and_tokenizer = lambda _: (
            None,
            gen.AutoTokenizer.from_pretrained(gen.BASE, padding_side="left"),
        )
    worker = app.Assistant(projected=True, table_context=False)
    if mode == "projected":
        if not (R / "vocabulary.json").exists():
            export(worker)
        decoder = BufferedGraphDecoder(worker.llm, worker.tok, project=True)
    else:
        decoder = TRT(worker.tok)
    worker.fast = dec = Trace(decoder)
    print("models ready", used(), flush=True)

    def one(uid):
        item = data[uid]
        idx = worker.index(item["docs"])
        torch.cuda.synchronize()
        t = time.perf_counter()
        a = worker.ask(item["question"], item["docs"], idx, fast=True)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000
        return dict(
            id=uid,
            ms=round(ms, 4),
            generation_ms=round(dec.ms, 4),
            server_ms=getattr(decoder, "core", None),
            prompt=sha(dec.text),
            evidence=sha(json.dumps(list(a["sources"].items()))),
            program=sha(a["program"] or ""),
            invalid=a["value"] is None,
            correct=bool(a["value"] == item["answer"]),
            review=bool(a["review"]),
            fallback=getattr(decoder, "fallback", False),
            memory_mib=used(),
        )

    val = [one(uid) for uid in split["validation"][:5]]
    (output / (tag + "-validation.json")).write_text(json.dumps(val, indent=2))
    print("validation ready", [(r["correct"], round(r["ms"])) for r in val], flush=True)
    if tag.startswith("smoke"):
        return
    torch.cuda.reset_peak_memory_stats()
    mem = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            mem.append(used())
            stop.wait(0.02)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    rows = []
    pairs = None
    if mode == "trt":
        pairs = [
            json.loads(line)
            for line in (output / "projected.jsonl").read_text().splitlines()
        ]
        assert len(pairs) == len(ids)
    with (output / (tag + ".jsonl")).open("x") as out:
        for i, uid in enumerate(ids):
            row = one(uid)
            if pairs is not None:
                assert all(
                    row[k] == pairs[i][k] for k in ("id", "prompt", "evidence")
                ), ("change in input", uid)
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
            if (i + 1) % 25 == 0:
                print(
                    i + 1,
                    "correct",
                    sum(r["correct"] for r in rows),
                    "p95",
                    round(np.percentile([r["ms"] for r in rows], 95), 1),
                    "peak",
                    round(max(mem)),
                    flush=True,
                )
    stop.set()
    th.join()
    peak = max(max(mem), max(r["memory_mib"] for r in rows))
    s = dict(
        mode=mode,
        tag=tag,
        n=len(rows),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(),
        base_mib=base,
        peak_mib=peak,
        peak_above_idle_mib=peak - base,
        samples=len(mem),
        host_torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        host_torch_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        previous_same_correct=sum(
            r["correct"] == q["projected"]["correct"] for r, q in zip(rows, ref)
        ),
    )
    for k in ["invalid", "correct", "review", "fallback"]:
        s[k] = sum(r[k] for r in rows)
    for k in ["ms", "generation_ms"]:
        for p in [50, 95]:
            s[f"p{p}_" + k] = float(np.percentile([r[k] for r in rows], p))
    (output / (tag + "-summary.json")).write_text(json.dumps(s, indent=2))
    print(s, flush=True)


with threadpoolctl.threadpool_limits(limits=3):
    run()
