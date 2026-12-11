"""EXPLORATORY: fine-tune Laya on 4 folds, predict the 5th, for every fold.

Runs in the hf-scorer container (it has the GPU and the pinned `laya` package):

    docker compose run --rm -T --entrypoint python3 hf-scorer \
        /app/scripts/laya_ft_train.py data/bakeoff/<run ID>-laya-ft [--smoke]

Training uses the package's own defaults (4 epochs, its learning rates), fixed before any result:
nothing is tuned on these posts. The token budgets are the ones Laya is scored with. Writes
``laya_ft.jsonl`` (same row format as ``laya.jsonl``) and ``laya_ft-meta.json``; a fold already
predicted is skipped. ``--smoke`` trains one epoch on 16 posts to check the code runs.
"""

import json
import os
import shutil
import sys
import time
import tomllib
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, "/hf/pylibs")
ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    import laya
    import torch
    from huggingface_hub import snapshot_download
    from laya.train import TrainConfig, finetune

    out = Path(sys.argv[1])
    if not out.is_absolute():
        out = ROOT / out
    smoke = "--smoke" in sys.argv
    with (ROOT / "config" / "classify.toml").open("rb") as f:
        cfg = tomllib.load(f)["bakeoff"]["laya"]
    spec = json.loads((out / "spec.json").read_text())
    base = snapshot_download(
        cfg["repo"],
        revision=cfg["revision"],
        allow_patterns=["*.json", "model.safetensors", "encoder/*", "tokenizer/*"],
        ignore_patterns=["multilingual/*", "typed-decisions/*", "eval/*"],
    )
    work = out / ("smoke" if smoke else "work")
    work.mkdir(exist_ok=True)
    folds = 1 if smoke else spec["folds"]
    for k in range(folds):
        done = work / f"fold{k}.jsonl"
        if done.exists():
            print(f"fold {k}: already predicted", flush=True)
            continue
        train = out / f"fold{k}-train.jsonl"
        test = read_jsonl(out / f"fold{k}-test.jsonl")
        if smoke:
            small = work / "train-16.jsonl"
            small.write_text("".join(train.read_text().splitlines(True)[:16]))
            train, test = small, test[:8]
        model_dir = work / f"fold{k}-model"
        shutil.rmtree(model_dir, ignore_errors=True)
        t0 = time.perf_counter()
        train_cfg = TrainConfig(
            max_len=cfg["max_len"],
            head_max_len=cfg["head_max_len"],
            **({"epochs": 1} if smoke else {}),
        )
        finetune(str(train), base, str(model_dir), train_cfg, device="cuda")
        trained = time.perf_counter() - t0
        torch.cuda.empty_cache()
        agent = laya.Agent(str(model_dir), device="cuda")
        rows = []
        for start in range(0, len(test), cfg["batch"]):
            chunk = test[start : start + cfg["batch"]]
            answers = agent.predict_batch(
                [r["state"] for r in chunk],
                spec["questions"],
                batch_size=len(chunk),
                max_len=cfg["max_len"],
                head_max_len=cfg["head_max_len"],
            )
            for r, res in zip(chunk, answers, strict=True):
                for decision, option_ids in spec["options"].items():
                    probs = res["answers"][decision]["probabilities"]
                    keys = list(spec["questions"][decision]["criteria"])
                    rows.append(
                        {
                            "item_id": r["item_id"],
                            "decision": decision,
                            "option_ids": option_ids,
                            "probabilities": [float(probs[key]) for key in keys],
                            "fold": k,
                        }
                    )
        del agent
        torch.cuda.empty_cache()
        shutil.rmtree(model_dir, ignore_errors=True)  # 800 MB a fold, and not needed again
        tmp = done.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(x) + "\n" for x in rows))
        tmp.replace(done)
        print(f"fold {k}: trained in {trained:.0f} s, {len(test)} posts predicted", flush=True)
    if not smoke:
        merged = "".join((work / f"fold{k}.jsonl").read_text() for k in range(folds))
        (out / "laya_ft.jsonl").write_text(merged)
        meta = {"model": "laya_ft", "exploratory": True, "folds": folds, "base": cfg["revision"]}
        (out / "laya_ft-meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    owner = os.environ.get("OWNER_UID"), os.environ.get("OWNER_GID")
    if os.geteuid() == 0 and all(owner):
        for path in [out, *out.rglob("*")]:
            os.chown(path, int(owner[0]), int(owner[1]))
    print("done", flush=True)


if __name__ == "__main__":
    main()
