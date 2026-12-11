"""EXPLORATORY: macro F1 of the fine-tuned Laya next to the other models, on the test posts.

    uv run python scripts/laya_ft_report.py data/bakeoff/<run ID> data/bakeoff/<run ID>-laya-ft

Reads the registered run (never writes there) and the fine-tuned predictions.
"""

import json
import sys
from pathlib import Path

import numpy as np

from cryptonlp.classify import bakeoff
from cryptonlp.classify.config import load_classify_config
from cryptonlp.schemas.labels import Task


def main() -> None:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    config = load_classify_config()
    items = bakeoff.read_items(run)
    ids = [int(i["item_id"]) for i in items]
    test = np.array([n for n, i in enumerate(items) if i["split"] == "test"])
    tops = bakeoff.topics(config)

    def scores(path: Path, kind: str) -> dict:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return bakeoff.decision_scores(config, ids, rows, kind=kind)

    models = {
        "Laya fine-tuned": scores(out / "laya_ft.jsonl", "probabilities"),
        "Laya as shipped": scores(run / "laya.jsonl", "probabilities"),
        "TF-IDF": scores(run / "tfidf.jsonl", "probabilities"),
        "SemIf": scores(run / "semif.jsonl", "logits"),
    }
    lines = [
        "# Fine-tuned Laya (exploratory)",
        "",
        f"Macro F1 on the {len(test)} test posts. Fine-tuned in {config.bakeoff.tfidf.folds} folds "
        "over the labeled set, each post predicted by a model that never saw it. Added after the "
        "registered results were known: it supports no confirmatory claim.",
        "",
        "| Model | Sentiment | Topic | Scam | Event |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, by_task in models.items():
        cells = []
        for task in (Task.SENTIMENT, Task.TOPIC, Task.SCAM, Task.EVENT):
            truth, pred = bakeoff.predictions(task, by_task[task], items, test, tops)
            f1 = bakeoff.macro_f1_of(task, truth, pred)(np.arange(len(test)))
            cells.append(f"{f1:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
