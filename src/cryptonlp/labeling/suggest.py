"""Model suggestions for the first labeling pass (manual v1.1, section 3).

A model outside the comparison answers the five tasks for each post, and Label Studio opens the
post with those answers selected; the annotator corrects them and submits. The model's prompt is
section 5 of the labeling manual, verbatim, and the manual must be the version registered in
the ledger. Re-labeling is never suggested (it stays blind), which also measures how far the
suggestions move the labels (``agreement.suggestion_pull``).

- ``suggest_batch``: ask the model about every post of a batch that has no annotation and no
  suggestion yet, and store the answers in ``labeling.suggestions``.
- ``push_suggestions``: send the stored answers to Label Studio as predictions, for posts that
  still have no annotation, and switch the project to pre-labeling.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from cryptonlp.classify.vllm import VllmClient, VllmError
from cryptonlp.labeling.config import SuggestSection
from cryptonlp.labeling.sample import PASS1
from cryptonlp.labeling.studio import Studio
from cryptonlp.labeling.tasks import TASKS

MANUAL_KEY = "labeling-manual"
TASKS_HEADING = "## 5. The tasks"
PROMPT_VERSION = "manual-section-5-v1"

INSTRUCTIONS = """\
You label social media posts about crypto for a research study. Follow the labeling manual \
below exactly. Label from the text of the post alone: you see nothing else. Answer the five \
tasks with the values listed after the manual.

{tasks}

## Values to answer with

{values}
"""


class SuggestError(RuntimeError):
    pass


def tasks_section(manual: str) -> str:
    """Section 5 of the manual (the task definitions), from its heading to the next section."""
    start = manual.find(TASKS_HEADING)
    if start < 0:
        raise SuggestError(f"the manual has no {TASKS_HEADING!r} section")
    end = manual.find("\n## ", start + len(TASKS_HEADING))
    return manual[start : end if end >= 0 else len(manual)].strip()


def _values_block() -> str:
    lines = []
    for spec in TASKS:
        kind = "one or more of" if spec.multiple else "exactly one of"
        options = ", ".join(f'"{o.value}" ({o.shown})' for o in spec.options)
        lines.append(f"- {spec.task.value} (task {spec.question}): {kind} {options}")
    return "\n".join(lines)


def system_prompt(manual: str) -> str:
    return INSTRUCTIONS.format(tasks=tasks_section(manual), values=_values_block())


def user_prompt(text: str) -> str:
    return f"Post:\n<<<\n{text}\n>>>"


def response_schema() -> dict[str, Any]:
    props: dict[str, Any] = {}
    for spec in TASKS:
        values = [o.value for o in spec.options]
        if spec.multiple:
            props[spec.task.value] = {
                "type": "array",
                "items": {"type": "string", "enum": values},
                "minItems": 1,
                "maxItems": len(values),
                # No "uniqueItems": vLLM's grammar backend refuses it; parse_answer dedupes.
            }
        else:
            props[spec.task.value] = {"type": "string", "enum": values}
    return {
        "type": "object",
        "properties": props,
        "required": [spec.task.value for spec in TASKS],
        "additionalProperties": False,
    }


def parse_answer(raw: str) -> dict[str, list[str]]:
    """The model's JSON as labels in the shape of ``labeling.annotations.labels``. An exclusive
    option chosen with others ("other" in topic, "none" in assets) is dropped: the others are
    the more specific answer."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SuggestError(f"not JSON: {raw[:200]!r}") from exc
    if not isinstance(data, dict):
        raise SuggestError(f"not an object: {raw[:200]!r}")
    labels: dict[str, list[str]] = {}
    for spec in TASKS:
        allowed = {o.value for o in spec.options}
        value = data.get(spec.task.value)
        values = value if isinstance(value, list) else [value]
        if not values or any(v not in allowed for v in values):
            raise SuggestError(f"{spec.task.value}: invalid answer {value!r}")
        clean = sorted(set(values))
        if not spec.multiple and len(clean) != 1:
            raise SuggestError(f"{spec.task.value} takes one answer, got {value!r}")
        if spec.exclusive in clean and len(clean) > 1:
            clean.remove(spec.exclusive)
        labels[spec.task.value] = clean
    return labels


def to_result(labels: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Labels as a Label Studio result (the same regions an annotation has)."""
    return [
        {
            "from_name": spec.task.value,
            "to_name": "text",
            "type": "choices",
            "value": {"choices": list(labels[spec.task.value])},
        }
        for spec in TASKS
    ]


def registered_manual(conn: psycopg.Connection, path: Path, version: str) -> str:
    """The manual's text, if the file is exactly the latest registered version and that
    version is ``version``. Suggestions are a change of procedure: they need it registered."""
    text = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    row = conn.execute(
        "SELECT version, content_sha256 FROM ledger.documents WHERE document_key = %s "
        "ORDER BY seq DESC LIMIT 1",
        (MANUAL_KEY,),
    ).fetchone()
    if row is None:
        raise SuggestError("the labeling manual is not registered in the ledger")
    reg_version, reg_sha = row
    if reg_version != version:
        raise SuggestError(
            f"the latest registered manual is version {reg_version}; suggestions need version "
            f"{version} registered first (config/labeling.toml [suggest] manual_version)"
        )
    if reg_sha != sha:
        raise SuggestError(
            f"{path} differs from the registered version {reg_version}: register the change "
            "as a new version, or restore the file"
        )
    return text


class Suggester:
    def __init__(self, config: SuggestSection, manual: str, client: VllmClient) -> None:
        self.config = config
        self.client = client
        self.system = system_prompt(manual)
        self.schema = response_schema()

    def __enter__(self) -> Suggester:
        return self

    def __exit__(self, *exc: object) -> None:
        self.client.close()

    @property
    def spec(self) -> dict[str, Any]:
        """Everything that decides the answers."""
        return {
            "model": self.config.model,
            "revision": self.config.revision,
            "prompt_version": PROMPT_VERSION,
            "system": self.system,
            "user": user_prompt("{text}"),
            "schema": self.schema,
            "max_tokens": self.config.max_tokens,
            "temperature": 0.0,
            "seed": 0,
        }

    @property
    def model_version(self) -> str:
        canonical = json.dumps(self.spec, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"suggest:{self.config.model}@{self.config.revision[:12]}:{digest[:12]}"

    def check_server(self) -> None:
        self.client.served()  # refuses a server on another model or revision

    def answer(self, text: str) -> tuple[dict[str, list[str]] | None, str]:
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user_prompt(text)},
        ]
        raw = self.client.chat_json(messages, self.schema, max_tokens=self.config.max_tokens)
        try:
            return parse_answer(raw), raw
        except SuggestError:
            return None, raw

    def answer_all(self, texts: Sequence[str]) -> list[tuple[dict[str, list[str]] | None, str]]:
        return self.client.map(self.answer, texts)


def make_suggester(config: SuggestSection, manual: str, url: str = "") -> Suggester:
    client = VllmClient(
        url or config.url,
        config.served_name,
        timeout=config.timeout_seconds,
        concurrency=config.concurrency,
    )
    return Suggester(config, manual, client)


@dataclass(frozen=True)
class SuggestStats:
    asked: int
    stored: int
    failed: int  # answers that were not valid labels: those posts start empty


def _batch_pass(conn: psycopg.Connection, batch_id: int) -> str:
    row = conn.execute(
        "SELECT pass FROM labeling.batches WHERE batch_id = %s", (batch_id,)
    ).fetchone()
    if row is None:
        raise SuggestError(f"no batch {batch_id}")
    if row[0] != PASS1:
        raise SuggestError(f"batch {batch_id} is a {row[0]} batch: re-labeling stays blind")
    return str(row[0])


def suggest_batch(
    conn: psycopg.Connection, suggester: Suggester, batch_id: int, *, run_id: str
) -> SuggestStats:
    _batch_pass(conn, batch_id)
    items = conn.execute(
        """
        SELECT i.item_id, p.text
        FROM labeling.items i
        JOIN clean.posts p USING (source, uri)
        WHERE i.batch_id = %s
          AND NOT EXISTS (SELECT 1 FROM labeling.annotations a WHERE a.item_id = i.item_id)
          AND NOT EXISTS (SELECT 1 FROM labeling.suggestions s WHERE s.item_id = i.item_id)
        ORDER BY i.position
        """,
        (batch_id,),
    ).fetchall()
    if not items:
        return SuggestStats(0, 0, 0)
    suggester.check_server()
    answers = suggester.answer_all([text for _, text in items])
    rows = [
        (item_id, suggester.model_version, Jsonb(labels), raw, run_id)
        for (item_id, _), (labels, raw) in zip(items, answers, strict=True)
        if labels is not None
    ]
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO labeling.suggestions (item_id, model_version, labels, raw, run_id) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (item_id) DO NOTHING",
            rows,
        )
    return SuggestStats(asked=len(items), stored=len(rows), failed=len(items) - len(rows))


def push_suggestions(conn: psycopg.Connection, studio: Studio, batch_id: int) -> int:
    """Send stored suggestions to Label Studio for posts still unannotated. Returns how many."""
    _batch_pass(conn, batch_id)
    row = conn.execute(
        "SELECT studio_project_id FROM labeling.batches WHERE batch_id = %s", (batch_id,)
    ).fetchone()
    if row is None or row[0] is None:
        raise SuggestError(f"batch {batch_id} is not in Label Studio yet (push it first)")
    project_id = int(row[0])
    pending = conn.execute(
        """
        SELECT s.item_id, i.studio_task_id, s.model_version, s.labels
        FROM labeling.suggestions s
        JOIN labeling.items i USING (item_id)
        WHERE i.batch_id = %s AND s.pushed_at IS NULL AND i.studio_task_id IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM labeling.annotations a WHERE a.item_id = s.item_id)
        ORDER BY i.position
        """,
        (batch_id,),
    ).fetchall()
    versions = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT s.model_version FROM labeling.suggestions s "
            "JOIN labeling.items i USING (item_id) WHERE i.batch_id = %s",
            (batch_id,),
        )
    }
    if len(versions) > 1:
        raise SuggestError(f"batch {batch_id} has suggestions from {sorted(versions)}")
    pushed = 0
    for item_id, task_id, model_version, labels in pending:
        prediction_id = studio.create_prediction(task_id, to_result(labels), model_version)
        conn.execute(
            "UPDATE labeling.suggestions SET studio_prediction_id = %s, pushed_at = now() "
            "WHERE item_id = %s",
            (prediction_id, item_id),
        )
        # One at a time: if a later call fails, the predictions already in Label Studio stay
        # recorded, and a re-run does not send them twice.
        conn.commit()
        pushed += 1
    # Label Studio accepts the model version only once a prediction has it. Set on every run,
    # so a run that failed after its last prediction is repaired by the next.
    any_pushed = conn.execute(
        "SELECT 1 FROM labeling.suggestions s JOIN labeling.items i USING (item_id) "
        "WHERE i.batch_id = %s AND s.pushed_at IS NOT NULL LIMIT 1",
        (batch_id,),
    ).fetchone()
    if any_pushed:
        studio.show_predictions(project_id, versions.pop())
    return pushed


__all__ = [
    "SuggestError",
    "SuggestStats",
    "Suggester",
    "VllmError",
    "make_suggester",
    "parse_answer",
    "push_suggestions",
    "registered_manual",
    "response_schema",
    "suggest_batch",
    "system_prompt",
    "tasks_section",
    "to_result",
]
