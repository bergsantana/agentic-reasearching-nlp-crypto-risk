"""EXPLORATORY: where OpenJev's time goes, and whether a memory setting makes it faster.

    docker compose run --rm -T --entrypoint python3 hf-scorer \
        /app/scripts/openjev_bench.py data/bakeoff/<run ID>-openjev-fast

The folder holds ``inputs.jsonl`` (the calibration posts), ``rubric.json`` and ``reference.jsonl``
(the registered run's OpenJev outputs for those posts). Scoring is the registered function
(``hf_score.openjev_entailment``), unchanged; what varies is the model's ``use_cache`` flag (a
key-value cache that a classifier never reads) and the batch size. Each setting is timed on the
first posts and checked against the reference; the fastest one that agrees is then run on all of
them. Writes ``bench.json`` there, after every step.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_score  # the registered scorer

SETTINGS = [(True, 16), (False, 16), (False, 8), (False, 4)]  # (use_cache, batch)
SAMPLE = 20
AGREE = 0.995


def main() -> None:
    work = Path(sys.argv[1])
    if not work.is_absolute():
        work = hf_score.ROOT / work
    cfg = hf_score.load_config("openjev")
    rows = hf_score.read_inputs(work)
    rubric = json.loads((work / "rubric.json").read_text())
    reference = {}
    for line in (work / "reference.jsonl").read_text().splitlines():
        r = json.loads(line)
        reference[(r["item_id"], r["decision"])] = dict(
            zip(r["option_ids"], r["entailment"], strict=True)
        )
    tok, model = hf_score.load(cfg, "cuda")
    text_cfg = model.config.get_text_config()

    def pairs_for(posts: list[dict]) -> tuple[list, list]:
        pairs, keys = [], []
        for r in posts:
            for d in rubric["decisions"]:
                for o in d["options"]:
                    hyp = hf_score.OPENJEV_TEMPLATE.format(
                        instr=d["question"], label=o["id"], crit=o["description"]
                    )
                    pairs.append((r["text"], hyp))
                    keys.append((r["item_id"], d["id"], o["id"]))
        return pairs, keys

    def run(posts: list[dict], use_cache: bool, batch: int, budget: int | None = None) -> dict:
        model.config.use_cache = use_cache
        text_cfg.use_cache = use_cache
        pairs, keys = pairs_for(posts)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if budget:
            ent = hf_score.entailment_by_tokens(
                tok, model, pairs, cfg["max_tokens"], "cuda", budget
            )
        else:
            ent = hf_score.openjev_entailment(
                tok, model, pairs, cfg["max_tokens"], "cuda", batch=batch
            )
        seconds = time.perf_counter() - t0
        got: dict = {}
        for (item, decision, option), p in zip(keys, ent, strict=True):
            got.setdefault((item, decision), {})[option] = p
        same = sum(
            max(v, key=v.get) == max(reference[k], key=reference[k].get) for k, v in got.items()
        )
        diff = max(abs(v[o] - reference[k][o]) for k, v in got.items() for o in v)
        return {
            "use_cache": use_cache,
            "batch": batch,
            "token_budget": budget,
            "posts": len(posts),
            "seconds": seconds,
            "seconds_per_post": seconds / len(posts),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "same_top_option": same / len(got),
            "largest_probability_difference": diff,
        }

    results: dict = {"sample": [], "full": None}

    full_only = len(sys.argv) > 2 and sys.argv[2] == "--full"
    name = sys.argv[3] if full_only else "bench"

    def save() -> None:
        (work / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")

    # A line every 100 batches, so a run that slows down shows when, and how full the card was.
    seen = {"batches": 0, "t": time.perf_counter()}

    def progress(*_: object) -> None:
        seen["batches"] += 1
        if seen["batches"] % 100 == 0:
            now = time.perf_counter()
            free, total = torch.cuda.mem_get_info()
            print(
                f"batch {seen['batches']}: {(now - seen['t']) / 100:.2f} s a batch, "
                f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB, "
                f"card in use {(total - free) / 2**30:.1f} GiB",
                flush=True,
            )
            seen["t"] = now

    getattr(model, model.base_model_prefix).register_forward_hook(progress)
    run(rows[:1], True, 4)  # warm-up, not recorded
    if full_only:
        seen.update(batches=0, t=time.perf_counter())
        budget = int(sys.argv[4]) if len(sys.argv) > 4 else None
        results["full"] = run(rows, False, 8, budget)
        save()
        print(json.dumps(results["full"]), flush=True)
        return
    for use_cache, batch in SETTINGS:
        r = run(rows[:SAMPLE], use_cache, batch)
        results["sample"].append(r)
        save()
        print(json.dumps(r), flush=True)
    good = [r for r in results["sample"] if r["same_top_option"] >= AGREE]
    best = min(good, key=lambda r: r["seconds"])
    print(f"fastest that agrees: use_cache={best['use_cache']} batch={best['batch']}", flush=True)
    results["full"] = run(rows, best["use_cache"], best["batch"])
    save()
    print(json.dumps(results["full"]), flush=True)


if __name__ == "__main__":
    main()
