"""Bake-off scorer for the transformers models: CryptoBERT, FinBERT, Wortega's OpenJev and Laya.

Runs inside the vLLM image (Compose service ``hf-scorer``), whose PyTorch supports the Blackwell
card, so the app image never needs PyTorch. Standalone on purpose: only the standard library,
torch and transformers, no ``cryptonlp`` import.

    docker compose run --rm hf-scorer <cryptobert|finbert|openjev|laya> data/bakeoff/<run ID>

Reads ``inputs.jsonl`` ({"item_id", "text"}) and, for OpenJev, ``rubric.json`` from the run
directory; models and pinned revisions from ``config/classify.toml`` ([bakeoff.<model>]).
Writes ``<model>.jsonl`` and ``<model>-meta.json`` there, and nothing else.

- CryptoBERT, FinBERT: the classifier's raw logits per post, with its own label names, as its
  model card runs it (truncated to ``max_tokens``).
- OpenJev 4B v5: for every rubric decision, each option becomes one NLI hypothesis over the post,
  ``The answer to "<question>" is <option>: <description>`` (its ``code/openjev_decide.py``), and
  the output is P(entailment) per option, scored as its ``modeling_openjev.py`` does
  (``Premise: ...\\nHypothesis: ...``, right padding, last-token pooling, softmax over its three
  classes). By default in fixed batches of 16, as in the registered run. With
  ``OPENJEV_TOKEN_BUDGET=4096`` a batch holds as many rows as fit in that many tokens, so very
  long posts no longer overflow the card (about 8 times faster; the same option on 99.89% of
  decisions on the calibration posts, 10 Dec 2026).
- Laya (Convai Innovations, English checkpoint, zero-shot): every rubric decision becomes one
  ``choice`` question whose options are keyed A, B, ... (neutral keys: the model card warns that
  an option's name can steer the answer), with the rubric's question and option descriptions. One
  ``predict_batch`` call answers all nine decisions for a batch of posts. The ``laya`` package is
  installed once into ``/hf/pylibs`` (the Hugging Face cache folder), pinned by version and wheel
  hash, outside the image:

      docker compose run --rm --entrypoint sh hf-scorer -c 'printf "laya==<version> \\\n  \
          --hash=sha256:<wheel hash>\n" > /tmp/r.txt && pip install --no-deps --require-hashes \
          --target /hf/pylibs -r /tmp/r.txt'
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import tomllib
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpumeter import GpuMeter

ROOT = Path(__file__).resolve().parents[1]
LAYA_LIBS = Path("/hf/pylibs")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
OPENJEV_TEMPLATE = 'The answer to "{instr}" is {label}: {crit}'
ENTAILMENT = "entailment"


def load_config(name: str) -> dict:
    with (ROOT / "config" / "classify.toml").open("rb") as f:
        return tomllib.load(f)["bakeoff"][name]


def read_inputs(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "inputs.jsonl").read_text().splitlines() if line]
    if not rows:
        sys.exit(f"{run}/inputs.jsonl is empty")
    return rows


def load(cfg: dict, device: str):
    kw = {"revision": cfg["revision"]}
    if cfg.get("subfolder"):
        kw["subfolder"] = cfg["subfolder"]
    tok = AutoTokenizer.from_pretrained(cfg["repo"], **kw)
    dtype = torch.bfloat16 if cfg.get("dtype") == "bfloat16" and device == "cuda" else torch.float32
    # Straight onto the GPU: a 4B model staged in RAM would pass Docker's memory cap here.
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["repo"], dtype=dtype, device_map={"": device}, low_cpu_mem_usage=True, **kw
    )
    model.eval()
    return tok, model


@torch.inference_mode()
def run_laya(
    cfg: dict, run: Path, rows: list[dict], device: str
) -> tuple[list[dict], dict, float, float]:
    """Laya's probability for every option of every rubric decision, per post, plus the seconds
    the model took to load and the seconds it took to score (the GPU meter wraps only the
    latter)."""
    t0 = time.perf_counter()
    os.environ.setdefault("USE_TF", "0")  # the model card: TensorFlow's abseil can hang loading
    sys.path.insert(0, str(LAYA_LIBS))
    import importlib.metadata

    try:
        version = importlib.metadata.version(cfg["package"])
    except importlib.metadata.PackageNotFoundError:
        sys.exit(f"{cfg['package']} is not installed in {LAYA_LIBS}: see this file's docstring")
    if version != cfg["package_version"]:
        sys.exit(f"laya {version} is installed, the config pins {cfg['package_version']}")
    import laya

    rubric = json.loads((run / "rubric.json").read_text())
    questions: dict[str, dict] = {}
    options: dict[str, tuple[list[str], list[str]]] = {}
    for d in rubric["decisions"]:
        keys = [LETTERS[i] for i in range(len(d["options"]))]
        questions[d["id"]] = {
            "type": "choice",
            "instructions": d["question"],
            "criteria": {k: o["description"] for k, o in zip(keys, d["options"], strict=True)},
        }
        options[d["id"]] = ([o["id"] for o in d["options"]], keys)
    agent = laya.Agent(cfg["repo"], device=device, revision=cfg["revision"])
    load_seconds = time.perf_counter() - t0
    results: list[dict] = []
    batch = cfg["batch"]
    with GpuMeter() as meter:
        t1 = time.perf_counter()
        for start in range(0, len(rows), batch):
            chunk = rows[start : start + batch]
            answers = agent.predict_batch(
                [r["text"] for r in chunk],
                questions,
                batch_size=len(chunk),
                max_len=cfg["max_len"],
                head_max_len=cfg["head_max_len"],
            )
            for row, res in zip(chunk, answers, strict=True):
                for decision, (option_ids, keys) in options.items():
                    probs = res["answers"][decision]["probabilities"]
                    results.append(
                        {
                            "item_id": row["item_id"],
                            "decision": decision,
                            "option_ids": option_ids,
                            "probabilities": [float(probs[k]) for k in keys],
                        }
                    )
        score_seconds = time.perf_counter() - t1
    meta = {
        "laya": version,
        "package_sha256": cfg["package_sha256"],
        "max_len": cfg["max_len"],
        "head_max_len": cfg["head_max_len"],
        "batch": batch,
        "gpu": meter.summary(len(rows)),
    }
    return results, meta, load_seconds, score_seconds


def classify_texts(tok, model, texts: list[str], max_tokens: int, device: str, batch: int):
    """Raw logits per text, in input order (batched by length for speed)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list[list[float] | None] = [None] * len(texts)
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        enc = tok(
            [texts[i] for i in idx],
            truncation=True,
            max_length=max_tokens,
            padding=True,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits.float().cpu().tolist()
        for i, row in zip(idx, logits, strict=True):
            out[i] = row
    return out


@torch.inference_mode()
def openjev_entailment(
    tok, model, pairs: list[tuple[str, str]], max_tokens: int, device: str, batch: int
) -> list[float]:
    """P(entailment) per (premise, hypothesis), as OpenJevCrossEncoder.predict computes it."""
    template = (
        getattr(model.config, "nli_template", None)
        or "Premise: {premise}\nHypothesis: {hypothesis}"
    )
    if getattr(model.config, "openjev_mlp_head", 0):
        sys.exit("this checkpoint has an MLP head; hf_score.py scores only the linear head")
    labels = {v: int(k) for k, v in model.config.id2label.items()}
    ent = labels[ENTAILMENT]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    text_cfg = model.config.get_text_config()
    if text_cfg.pad_token_id is None:
        text_cfg.pad_token_id = tok.pad_token_id
    backbone = getattr(model, model.base_model_prefix)
    texts = [template.format(premise=p.strip(), hypothesis=h.strip()) for p, h in pairs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list[float] = [float("nan")] * len(texts)
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        enc = tok(
            [texts[i] for i in idx],
            truncation=True,
            max_length=max_tokens,
            padding=True,
            return_tensors="pt",
        ).to(device)
        h = backbone(**enc).last_hidden_state
        last = enc["attention_mask"].sum(1) - 1
        pooled = h[torch.arange(h.shape[0], device=h.device), last]
        probs = torch.softmax(model.score(pooled).float(), -1).cpu()
        for i, row in zip(idx, probs, strict=True):
            out[i] = float(row[ent])
    return out


@torch.inference_mode()
def entailment_by_tokens(
    tok, model, pairs: list, max_tokens: int, device: str, budget: int, max_batch: int = 32
) -> list[float]:
    """The registered scoring with one change: a batch holds as many pairs as fit in ``budget``
    tokens (rows times the longest row), not a fixed 16. Many short posts go together and a very
    long one goes almost alone, so no batch outgrows the card. Same template, padding, pooling
    and head as ``openjev_entailment``."""
    template = (
        getattr(model.config, "nli_template", None)
        or "Premise: {premise}\nHypothesis: {hypothesis}"
    )
    labels = {v: int(k) for k, v in model.config.id2label.items()}
    ent = labels[ENTAILMENT]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if model.config.get_text_config().pad_token_id is None:
        model.config.get_text_config().pad_token_id = tok.pad_token_id
    backbone = getattr(model, model.base_model_prefix)
    texts = [template.format(premise=p.strip(), hypothesis=h.strip()) for p, h in pairs]
    lengths = [len(ids) for ids in tok(texts, truncation=True, max_length=max_tokens)["input_ids"]]
    batches: list[list[int]] = [[]]
    for i in sorted(range(len(texts)), key=lengths.__getitem__):  # shortest first
        grown = len(batches[-1]) + 1
        if batches[-1] and (grown * lengths[i] > budget or grown > max_batch):
            batches.append([])
        batches[-1].append(i)
    out: list[float] = [float("nan")] * len(texts)
    for idx in batches:
        enc = tok(
            [texts[i] for i in idx],
            truncation=True,
            max_length=max_tokens,
            padding=True,
            return_tensors="pt",
        ).to(device)
        h = backbone(**enc).last_hidden_state
        last = enc["attention_mask"].sum(1) - 1
        pooled = h[torch.arange(h.shape[0], device=h.device), last]
        probs = torch.softmax(model.score(pooled).float(), -1).cpu()
        for i, row in zip(idx, probs, strict=True):
            out[i] = float(row[ent])
    return out


# Free memory each model needs before it may start, in GiB (GPU, RAM). OpenJev 4B holds 8.5 GiB
# of BF16 weights; 4 Nov 2026, scorers next to the vLLM servers pushed Docker past its RAM cap
# and Postgres into crash recovery, so the scorer refuses instead of trying.
NEEDS_GIB = {
    "openjev": (10.5, 3.0),
    "cryptobert": (1.5, 2.0),
    "finbert": (1.5, 2.0),
    "laya": (3.0, 4.0),
}


def preflight(name: str, device: str) -> None:
    gpu, ram = NEEDS_GIB[name]
    with open("/proc/meminfo") as f:
        info = dict(line.split(":", 1) for line in f)
    avail = int(info["MemAvailable"].split()[0]) / 2**20
    if avail < ram:
        sys.exit(f"only {avail:.1f} GiB of RAM free, {name} needs {ram}: stop something first")
    if device == "cuda":
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free < gpu:
            sys.exit(
                f"only {free:.1f} GiB free on the GPU, {name} needs {gpu}: stop the vLLM servers "
                "first (docker compose --profile gpu stop)"
            )


def give_back(*paths: Path) -> None:
    """The container runs as root (the shared Hugging Face cache is root's); hand the outputs
    to the host user (OWNER_UID/OWNER_GID, set by Compose)."""
    uid, gid = os.environ.get("OWNER_UID"), os.environ.get("OWNER_GID")
    if os.geteuid() == 0 and uid and gid:
        for path in paths:
            os.chown(path, int(uid), int(gid))


def token_budget() -> int:
    """OPENJEV_TOKEN_BUDGET: 0 or unset scores OpenJev in fixed batches of 16, as the registered
    run did; a number sizes its batches by tokens instead (the faster setup)."""
    return int(os.environ.get("OPENJEV_TOKEN_BUDGET") or 0)


def score_hf(
    name: str, cfg: dict, run: Path, rows: list[dict], tok, model, device: str
) -> list[dict]:
    """The scores of the three transformers models (not Laya), one row per post or decision."""
    texts = [r["text"] for r in rows]
    if name == "openjev":
        rubric = json.loads((run / "rubric.json").read_text())
        pairs, keys = [], []
        for r in rows:
            for d in rubric["decisions"]:
                for o in d["options"]:
                    hyp = OPENJEV_TEMPLATE.format(
                        instr=d["question"], label=o["id"], crit=o["description"]
                    )
                    pairs.append((r["text"], hyp))
                    keys.append((r["item_id"], d["id"], o["id"]))
        budget = token_budget()
        if budget:
            model.config.use_cache = False
            model.config.get_text_config().use_cache = False
            ent = entailment_by_tokens(tok, model, pairs, cfg["max_tokens"], device, budget)
        else:
            ent = openjev_entailment(tok, model, pairs, cfg["max_tokens"], device, batch=16)
        grouped: dict[tuple, dict] = {}
        for (item_id, decision, option), p in zip(keys, ent, strict=True):
            g = grouped.setdefault(
                (item_id, decision),
                {"item_id": item_id, "decision": decision, "option_ids": [], "entailment": []},
            )
            g["option_ids"].append(option)
            g["entailment"].append(p)
        return list(grouped.values())
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    logits = classify_texts(tok, model, texts, cfg["max_tokens"], device, batch=64)
    return [
        {"item_id": r["item_id"], "labels": labels, "logits": lg}
        for r, lg in zip(rows, logits, strict=True)
    ]


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in {"cryptobert", "finbert", "openjev", "laya"}:
        sys.exit(__doc__)
    name, run = sys.argv[1], Path(sys.argv[2])
    if not run.is_absolute():
        run = ROOT / run
    fast = name == "openjev" and token_budget() > 0
    if fast:  # before the first CUDA allocation: segments that grow instead of fragmenting
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cfg = load_config(name)
    rows = read_inputs(run)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    preflight(name, device)
    started = time.perf_counter()
    if name == "laya":
        results, extra, load_seconds, score_seconds = run_laya(cfg, run, rows, device)
        loaded = started + load_seconds
        tok = model = None
    else:
        tok, model = load(cfg, device)
        loaded = time.perf_counter()
        with GpuMeter() as meter:  # the card's power and memory, scoring only
            t1 = time.perf_counter()
            results = score_hf(name, cfg, run, rows, tok, model, device)
            score_seconds = time.perf_counter() - t1
        extra = {"gpu": meter.summary(len(rows))}
        if fast:
            extra["token_budget"] = token_budget()
            extra["alloc_conf"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    tmp = run / f".{name}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in results))
    os.replace(tmp, run / f"{name}.jsonl")
    meta = {
        "model": name,
        "repo": cfg["repo"],
        "subfolder": cfg.get("subfolder"),
        "revision": cfg["revision"],
        "max_tokens": cfg.get("max_tokens"),
        "posts": len(rows),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "dtype": str(next(model.parameters()).dtype) if model is not None else "laya",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "load_seconds": loaded - started,
        "score_seconds": score_seconds,
        **extra,
    }
    (run / f"{name}-meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    give_back(run / f"{name}.jsonl", run / f"{name}-meta.json")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
