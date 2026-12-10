"""Intra-annotator agreement: the first pass against the blind re-labeling (claims R2).

Single-label tasks (sentiment, scam, event): Cohen's kappa over the paired posts. Multi-label
tasks (topic, entity): Cohen's kappa for each label as a yes/no decision, their unweighted
mean over the labels used, and the share of posts with exactly the same set. Pairs where either
pass flagged a problem (not English, unreadable) are counted, not scored.

Suggestions (manual v1.1): the first pass opens with a model's answers selected, the
re-labeling does not. On the re-labeled posts that had a suggestion, the share of answers equal
to the suggestion in the first pass, minus that share in the blind re-labeling, is how far the
suggestions pulled the labels (``suggestion_pull``, per task). Near 0: the annotator kept the
suggestion only when they would have chosen it anyway.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from datetime import timedelta
from typing import Any

import psycopg

from cryptonlp.labeling.sample import PASS1, RELABEL
from cryptonlp.labeling.tasks import SPECS
from cryptonlp.schemas.labels import Task


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Cohen's kappa for two ratings of the same items; None when chance agreement is 1
    (both passes used a single category), where kappa is undefined."""
    if len(a) != len(b):
        raise ValueError("the two passes must rate the same items")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def task_agreement(
    task: Task, first: Sequence[Sequence[str]], second: Sequence[Sequence[str]]
) -> dict[str, Any]:
    n = len(first)
    same = sum(set(x) == set(y) for x, y in zip(first, second, strict=True))
    out: dict[str, Any] = {"n": n, "exact_agreement": same / n if n else None}
    spec = SPECS[task]
    if not spec.multiple:
        out["kappa"] = cohen_kappa([x[0] for x in first], [y[0] for y in second])
        return out
    per_label: dict[str, float | None] = {}
    for option in spec.options:
        v = option.value
        per_label[v] = cohen_kappa([v in x for x in first], [v in y for y in second])
    defined = [k for k in per_label.values() if k is not None]
    out["kappa_per_label"] = per_label
    out["kappa"] = sum(defined) / len(defined) if defined else None
    return out


def agreement(conn: psycopg.Connection, min_gap: timedelta) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT a.labels, a.problem, a.updated_at, b.labels, b.problem, b.created_at
        FROM labeling.items r
        JOIN labeling.current b ON b.item_id = r.item_id
        JOIN labeling.items f ON f.pass = %s AND f.source = r.source AND f.uri = r.uri
        JOIN labeling.current a ON a.item_id = f.item_id
        WHERE r.pass = %s AND NOT b.cancelled AND NOT a.cancelled
        """,
        (PASS1, RELABEL),
    ).fetchall()
    scored = [(a, b) for a, pa, _, b, pb, _ in rows if a is not None and b is not None]
    gaps = [created - first_updated for _, _, first_updated, _, _, created in rows]
    report: dict[str, Any] = {
        "pairs": len(rows),
        "scored": len(scored),
        "problem_in_either": sum(1 for r in rows if r[1] is not None or r[4] is not None),
        "problem_agreement": sum(1 for r in rows if r[1] == r[4]) / len(rows) if rows else None,
        "min_gap_days": min(gaps).total_seconds() / 86400 if gaps else None,
        "gap_violations": sum(1 for g in gaps if g < min_gap),
        "tasks": {},
    }
    for task in Task:
        report["tasks"][task.value] = task_agreement(
            task, [a[task.value] for a, _ in scored], [b[task.value] for _, b in scored]
        )
    report["suggestions"] = suggestion_pull(conn)
    return report


def suggestion_pull(conn: psycopg.Connection) -> dict[str, Any]:
    """Agreement with the suggestion: all suggested first-pass posts, and the re-labeled ones
    with and without the suggestion shown."""
    shown = conn.execute(
        """
        SELECT s.labels, a.labels
        FROM labeling.suggestions s
        JOIN labeling.current a USING (item_id)
        WHERE s.pushed_at IS NOT NULL AND a.labels IS NOT NULL
        """
    ).fetchall()
    paired = conn.execute(
        """
        SELECT s.labels, a.labels, b.labels
        FROM labeling.items r
        JOIN labeling.current b ON b.item_id = r.item_id
        JOIN labeling.items f ON f.pass = %s AND f.source = r.source AND f.uri = r.uri
        JOIN labeling.current a ON a.item_id = f.item_id
        JOIN labeling.suggestions s ON s.item_id = f.item_id AND s.pushed_at IS NOT NULL
        WHERE r.pass = %s AND a.labels IS NOT NULL AND b.labels IS NOT NULL
        """,
        (PASS1, RELABEL),
    ).fetchall()

    def same(pairs: Sequence[tuple[Any, Any]], task: str) -> float | None:
        if not pairs:
            return None
        return sum(set(x[task]) == set(y[task]) for x, y in pairs) / len(pairs)

    tasks: dict[str, Any] = {}
    for task in Task:
        t = task.value
        with_shown = same([(s, a) for s, a, _ in paired], t)
        blind = same([(s, b) for s, _, b in paired], t)
        tasks[t] = {
            "kept_all_suggested": same(shown, t),
            "kept_relabeled_first_pass": with_shown,
            "matched_relabeled_blind": blind,
            "pull": None if with_shown is None or blind is None else with_shown - blind,
        }
    return {"suggested": len(shown), "suggested_and_relabeled": len(paired), "tasks": tasks}
