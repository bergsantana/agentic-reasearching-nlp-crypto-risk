"""EXPLORATORY: AutoTrust's JEV-9B served by vLLM instead of Ollama, to score faster.

    uv run python scripts/jev9b_vllm_score.py data/bakeoff/<run ID> <output folder>

The registered run used the Ollama build and is not touched: this reads it and writes into its
own folder. The server (weights at revision 7ac669b8, downloaded to ~/.cache/jev9b-vllm,
compressed to FP8 as it loads so the 9B model fits a 16 GB card):

    docker run -d --name cryptonlp-jev9b-vllm --gpus all --ipc=host --oom-score-adj 800 \
      -p 127.0.0.1:8004:8000 -v $HOME/.cache/jev9b-vllm:/model:ro -e HF_HUB_OFFLINE=1 \
      vllm/vllm-openai:v0.33.0 /model --served-model-name autotrust/JEV-9B --dtype bfloat16 \
      --quantization fp8 --enable-lora --max-lora-rank 32 \
      --lora-modules jev-decision=/model/adapter_vllm --logprobs-mode processed_logprobs \
      --max-model-len 4096 --max-num-seqs 32 --max-num-batched-tokens 8192 \
      --gpu-memory-utilization 0.90

A decision is one prefill step, read as the log-probabilities of the option tokens, plus the
decision head's bias, divided by its temperature (the model card's recipe). The prompt format is
the one that reproduces the Ollama outputs (tried against the registered run, 10 Dec 2026: same
answer on 180 of 180 decisions; "A) description" matched 179, "A) A - description" 178).
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from cryptonlp.classify import bakeoff
from cryptonlp.classify.config import load_classify_config
from cryptonlp.classify.gpumeter import GpuMeter
from cryptonlp.schemas.labels import Task

MODEL_DIR = Path(os.path.expanduser("~/.cache/jev9b-vllm"))
URL = "http://127.0.0.1:8004"
CONCURRENCY = 32


def main() -> None:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    head = json.loads((MODEL_DIR / "adapter_vllm" / "decision_head.json").read_text())
    temperature = json.loads((MODEL_DIR / "calibration.json").read_text())["per_kind"]["choice"]
    first = head["slots"]["ranges"]["choice"][0]
    config = load_classify_config()
    questions = bakeoff.autotrust_questions(config)
    options = {d.id: [o.id for o in d.prompt_options()] for d in config.rubric.decisions}
    posts = bakeoff._inputs(run)
    client = httpx.Client(base_url=URL, timeout=600)

    def decide(job: tuple[dict, str]) -> dict:
        post, qid = job
        q = questions[qid]
        keys = list(q["criteria"])
        lines = "\n".join(f"{k}) {k}: {q['criteria'][k]}" for k in keys)
        prompt = (
            f"[kind] choice\n[state] {post['text']}\n[question] {q['instructions']}\n"
            f"[options]\n{lines}\n[decision]:"
        )
        ids = head["verbalizer_ids"][first : first + len(keys)]
        body = {
            "model": "jev-decision",
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 1.0,
            "logprobs": len(ids),
            "allowed_token_ids": ids,
            "add_special_tokens": False,
            "return_tokens_as_token_ids": True,
        }
        r = client.post("/v1/completions", json=body)
        if r.status_code != 200:
            raise SystemExit(f"post {post['item_id']}, {qid}: HTTP {r.status_code}: {r.text[:300]}")
        top = r.json()["choices"][0]["logprobs"]["top_logprobs"][0]
        logp = {int(k.split(":")[1]): v for k, v in top.items()}
        z = [(logp.get(t, -1e9) + head["bias"][first + i]) / temperature for i, t in enumerate(ids)]
        e = [math.exp(x - max(z)) for x in z]
        return {
            "item_id": post["item_id"],
            "decision": qid,
            "option_ids": options[qid],
            "probabilities": [x / sum(e) for x in e],
        }

    jobs = [(p, qid) for p in posts for qid in questions]
    decide(jobs[0])  # warm-up, not timed
    with GpuMeter() as meter:
        started = time.perf_counter()
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            rows = list(pool.map(decide, jobs))
        seconds = time.perf_counter() - started
    (out / "autotrust.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {
        "model": "autotrust",
        "serving": "vllm v0.33.0, FP8 at load, autotrust/JEV-9B@7ac669b8 + adapter_vllm",
        "posts": len(posts),
        "decisions": len(rows),
        "score_seconds": seconds,
        "concurrency": CONCURRENCY,
        "gpu": meter.summary(len(posts)),
    }
    (out / "autotrust-meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # against the registered (Ollama) run
    reference = {}
    for line in (run / "autotrust.jsonl").read_text().splitlines():
        r = json.loads(line)
        reference[(r["item_id"], r["decision"])] = r["probabilities"]
    same, diffs = 0, []
    for r in rows:
        want = reference[(r["item_id"], r["decision"])]
        got = r["probabilities"]
        same += got.index(max(got)) == want.index(max(want))
        diffs.append(max(abs(a - b) for a, b in zip(got, want, strict=True)))
    items = bakeoff.read_items(run)
    ids = [int(i["item_id"]) for i in items]
    test = np.array([n for n, i in enumerate(items) if i["split"] == "test"])
    tops = bakeoff.topics(config)
    f1: dict = {}
    for name, path in (("registered_ollama", run), ("vllm", out)):
        scored = [json.loads(x) for x in (path / "autotrust.jsonl").read_text().splitlines()]
        by_task = bakeoff.decision_scores(config, ids, scored, kind="probabilities")
        f1[name] = {}
        for task in (Task.SENTIMENT, Task.TOPIC, Task.SCAM, Task.EVENT):
            truth, pred = bakeoff.predictions(task, by_task[task], items, test, tops)
            f1[name][task.value] = bakeoff.macro_f1_of(task, truth, pred)(np.arange(len(test)))
    registered = json.loads((run / "autotrust-meta.json").read_text())
    comparison = {
        "decisions": len(rows),
        "same_top_option": same,
        "share": same / len(rows),
        "mean_largest_difference": float(np.mean(diffs)),
        "largest_difference": max(diffs),
        "test_macro_f1": f1,
        "seconds": {"registered_ollama": registered["score_seconds"], "vllm": seconds},
        "speedup": registered["score_seconds"] / seconds,
        "gpu": {"registered_ollama": registered.get("gpu"), "vllm": meta["gpu"]},
    }
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps({k: v for k, v in comparison.items() if k != "gpu"}, indent=2))
    g = meta["gpu"] or {}
    print(
        f"energy per 1,000 posts above idle: {g.get('energy_wh_net_per_1000_posts', 0):.1f} Wh; "
        f"peak memory {g.get('peak_memory_mib', 0) / 1024:.1f} GiB"
    )


if __name__ == "__main__":
    main()
