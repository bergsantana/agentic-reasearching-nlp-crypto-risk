"""EXPLORATORY: data for fine-tuning Laya on the author's labels, in 5 folds.

Added after the test results were seen, so nothing here is confirmatory: H2 is about Laya as it
ships. Reads a bake-off run and writes only into its own output folder.

    uv run python scripts/laya_ft_prepare.py data/bakeoff/<run ID> data/bakeoff/<run ID>-laya-ft

The folds are the TF-IDF reference's (same function, seed and stratification), so the two trained
models are compared on identical splits. Every post is predicted by a model that never saw it.
"""

import json
import sys
import warnings
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from cryptonlp.classify import bakeoff
from cryptonlp.classify.config import NO, YES, load_classify_config
from cryptonlp.classify.prompt import LETTERS
from cryptonlp.schemas.labels import Task


def main() -> None:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    config = load_classify_config()
    items = bakeoff.read_items(run)
    text = {int(r["item_id"]): r["text"] for r in bakeoff._inputs(run)}
    tops = bakeoff.topics(config)
    topic_decisions = [d.id for d in config.rubric.for_task(Task.TOPIC)]

    # The same questions Laya is asked at scoring time (scripts/hf_score.py run_laya).
    questions, options = {}, {}
    for d in config.rubric.decisions:
        opts = d.prompt_options()
        questions[d.id] = {
            "type": "choice",
            "instructions": d.question,
            "criteria": {LETTERS[i]: o.description for i, o in enumerate(opts)},
        }
        options[d.id] = [o.id for o in opts]

    def gold(item: dict) -> dict[str, str]:
        """Each decision's right answer, as the letter of the option the author chose."""
        out = {}
        for task in bakeoff.SINGLE_TASKS:
            (d,) = config.rubric.for_task(task)
            out[d.id] = LETTERS[options[d.id].index(item[task.value][0])]
        for topic, decision in zip(tops, topic_decisions, strict=True):
            answer = YES if topic in item[Task.TOPIC.value] else NO
            out[decision] = LETTERS[options[decision].index(answer)]
        return out

    cfg = config.bakeoff.tfidf
    y = bakeoff.single_truth(items, Task.SENTIMENT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        folds = list(StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.seed).split(y, y))
    for k, (train, test) in enumerate(folds):
        with (out / f"fold{k}-train.jsonl").open("w") as f:
            for i in train:
                row = {
                    "state": text[int(items[i]["item_id"])],
                    "questions": questions,
                    "expected": gold(items[i]),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (out / f"fold{k}-test.jsonl").open("w") as f:
            for i in test:
                item_id = int(items[i]["item_id"])
                f.write(json.dumps({"item_id": item_id, "state": text[item_id]}) + "\n")
        print(f"fold {k}: {len(train)} to train, {len(test)} to predict")
    spec = {"questions": questions, "options": options, "folds": len(folds), "seed": cfg.seed}
    (out / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
