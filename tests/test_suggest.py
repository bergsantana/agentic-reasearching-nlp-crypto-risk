"""Step 4, manual v1.1: model suggestions for the first labeling pass."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import httpx
import psycopg
import pytest

from cryptonlp.classify.vllm import VllmClient
from cryptonlp.labeling import MANUAL, sample, store
from cryptonlp.labeling import agreement as agr
from cryptonlp.labeling import suggest as sg
from cryptonlp.labeling.config import LabelingConfig, SuggestSection, load_labeling_config
from cryptonlp.labeling.studio import Studio
from cryptonlp.labeling.tasks import TASKS, read_result
from cryptonlp.ledger import append
from cryptonlp.schemas.common import Phase
from cryptonlp.schemas.ledger import Document, DocumentKind
from tests.test_labeling import AFTER_DAY, DAY, RUN, SMALL, FakeStudio, day, region
from tests.test_loop import clear_ledger

__all__ = ["day"]  # the labeled day's fixture, shared with test_labeling

MANUAL_TEXT = Path(MANUAL).read_text(encoding="utf-8")
ANSWER = {
    "sentiment": "negative",
    "topic": ["security_incident", "price_talk"],
    "scam": "organic",
    "event": "hack",
    "entity": ["token:ETH"],
}


class FakeVllm:
    """The suggester's server: answers every post with ``answer``, or with ``bad`` for texts
    in ``bad_for``."""

    def __init__(self, answer: dict[str, Any], bad_for: tuple[str, ...] = ()) -> None:
        self.answer = answer
        self.bad_for = bad_for
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            name = SuggestSection().served_name
            return httpx.Response(200, json={"data": [{"id": name, "root": "x"}]})
        body = json.loads(request.content)
        self.bodies.append(body)
        post = body["messages"][1]["content"]
        content = "{not json" if any(b in post for b in self.bad_for) else json.dumps(self.answer)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def suggester(fake: FakeVllm, config: SuggestSection | None = None) -> sg.Suggester:
    config = config or SuggestSection(enabled=True)
    client = VllmClient(
        "http://suggester", config.served_name, transport=httpx.MockTransport(fake), concurrency=2
    )
    return sg.Suggester(config, MANUAL_TEXT, client)


# --- prompt and answers ----------------------------------------------------------------------


def test_the_prompt_is_section_5_of_the_manual_verbatim() -> None:
    section = sg.tasks_section(MANUAL_TEXT)
    assert section.startswith("## 5. The tasks") and "## 6." not in section
    assert "### 5.5 Assets referred to" in section
    prompt = sg.system_prompt(MANUAL_TEXT)
    assert section in prompt
    for spec in TASKS:
        for option in spec.options:
            assert f'"{option.value}"' in prompt
    with pytest.raises(sg.SuggestError, match=r"no '## 5\. The tasks'"):
        sg.tasks_section("# A manual without tasks")


def test_the_schema_matches_the_interface() -> None:
    schema = sg.response_schema()
    assert schema["required"] == [s.task.value for s in TASKS]
    for spec in TASKS:
        prop = schema["properties"][spec.task.value]
        enum = prop["items"]["enum"] if spec.multiple else prop["enum"]
        assert enum == [o.value for o in spec.options]


def test_answers_are_read_as_labels_and_round_trip_through_label_studio() -> None:
    labels = sg.parse_answer(json.dumps(ANSWER))
    assert labels == {
        "sentiment": ["negative"],
        "topic": ["price_talk", "security_incident"],
        "scam": ["organic"],
        "event": ["hack"],
        "entity": ["token:ETH"],
    }
    # A suggestion submitted unchanged reads back as the same labels.
    assert read_result(sg.to_result(labels)).labels == labels
    # An exclusive option chosen with others is dropped.
    mixed = {**ANSWER, "topic": ["other", "macro"], "entity": ["none", "token:BTC"]}
    out = sg.parse_answer(json.dumps(mixed))
    assert out["topic"] == ["macro"] and out["entity"] == ["token:BTC"]


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ("{not json", "not JSON"),
        ("[1]", "not an object"),
        (json.dumps({**ANSWER, "sentiment": "bullish"}), "sentiment: invalid"),
        (json.dumps({**ANSWER, "topic": []}), "topic: invalid"),
        (json.dumps({k: v for k, v in ANSWER.items() if k != "event"}), "event: invalid"),
    ],
)
def test_invalid_answers_are_refused(raw: str, error: str) -> None:
    with pytest.raises(sg.SuggestError, match=error):
        sg.parse_answer(raw)


def test_the_model_version_follows_the_prompt_and_the_revision() -> None:
    fake = FakeVllm(ANSWER)
    a = suggester(fake)
    b = suggester(fake, SuggestSection(enabled=True, revision="0" * 40))
    assert a.model_version.startswith("suggest:RedHatAI/phi-4-quantized.w4a16@e05cd2e17a84:")
    assert a.model_version != b.model_version
    labels, _ = a.answer("Bridge drained, ETH dumping")
    assert labels is not None and labels["event"] == ["hack"]
    body = fake.bodies[0]
    assert body["temperature"] == 0.0 and body["response_format"]["type"] == "json_schema"
    assert body["messages"][0]["content"] == a.system


def test_config_ships_suggestions_on_and_the_server_is_not_in_the_hash() -> None:
    config = load_labeling_config()
    assert config.suggest.enabled and config.suggest.manual_version == "1.4"
    moved = config.model_copy(
        update={"suggest": config.suggest.model_copy(update={"url": "http://elsewhere"})}
    )
    assert moved.sha256 == config.sha256
    other = config.model_copy(
        update={"suggest": config.suggest.model_copy(update={"revision": "0" * 40})}
    )
    assert other.sha256 != config.sha256
    assert LabelingConfig().suggest.enabled is False  # off unless the config says so


# --- with the database -----------------------------------------------------------------------


class SuggestStudio(FakeStudio):
    def __init__(self) -> None:
        super().__init__()
        self.prelabel: dict[int, str] = {}
        self.predictions: dict[int, list[dict[str, Any]]] = {}
        self.versions: set[str] = set()

    def show_predictions(self, project_id: int, model_version: str) -> None:
        # As Label Studio: the version must exist as a prediction first.
        assert model_version in self.versions, "Model version doesn't exist"
        self.prelabel[project_id] = model_version

    def create_prediction(
        self, task_id: int, result: list[dict[str, Any]], model_version: str
    ) -> int:
        self.predictions[task_id] = result
        self.versions.add(model_version)
        return 9000 + task_id


def register(
    conn: psycopg.Connection, content: str, version: str, supersedes: int | None = None
) -> int:
    return append(
        conn,
        Document(
            document_key="labeling-manual",
            kind=DocumentKind.LABELING_MANUAL,
            title="Labeling manual",
            version=version,
            content=content,
            content_sha256=hashlib.sha256(content.encode()).hexdigest(),
            supersedes=supersedes,
            change_reason=None if supersedes is None else "suggestions",
            phase=Phase.DEVELOPMENT,
            run_id=RUN,
        ),
    ).seq


@pytest.mark.db
def test_suggestions_need_the_manual_registered(day: psycopg.Connection, tmp_path: Path) -> None:
    clear_ledger(day)
    path = tmp_path / "manual.md"
    path.write_text(MANUAL_TEXT, encoding="utf-8")
    with pytest.raises(sg.SuggestError, match="not registered"):
        sg.registered_manual(day, path, "1.1")
    first = register(day, "# Manual 1.0", "1.0")
    with pytest.raises(sg.SuggestError, match=r"version 1\.0; suggestions need version 1\.1"):
        sg.registered_manual(day, path, "1.1")
    register(day, MANUAL_TEXT, "1.1", supersedes=first)
    assert sg.registered_manual(day, path, "1.1") == MANUAL_TEXT
    path.write_text(MANUAL_TEXT + "\nedited\n", encoding="utf-8")
    with pytest.raises(sg.SuggestError, match=r"differs from the registered version 1\.1"):
        sg.registered_manual(day, path, "1.1")
    clear_ledger(day)


@pytest.mark.db
def test_suggest_and_push_skip_labeled_posts_and_relabeling(day: psycopg.Connection) -> None:
    fake_studio = SuggestStudio()
    studio = cast(Studio, fake_studio)
    batch = sample.draw_pass1(day, SMALL, DAY.date(), now=AFTER_DAY, run_id=RUN, seed=3)
    project = store.push(day, studio, batch.batch_id)
    fake_studio.annotate(project, only=0)  # labeled before suggestions began
    store.pull(day, studio, now=AFTER_DAY, run_id=RUN)

    bad_text = day.execute(
        "SELECT p.text FROM labeling.items i JOIN clean.posts p USING (source, uri) "
        "WHERE i.batch_id = %s AND i.position = 1",
        (batch.batch_id,),
    ).fetchone()
    assert bad_text is not None
    s = suggester(FakeVllm(ANSWER, bad_for=(bad_text[0],)))
    stats = sg.suggest_batch(day, s, batch.batch_id, run_id=RUN)
    assert (stats.asked, stats.stored, stats.failed) == (9, 8, 1)
    assert sg.suggest_batch(day, s, batch.batch_id, run_id=RUN).asked == 1  # only the failed

    assert sg.push_suggestions(day, studio, batch.batch_id) == 8
    assert fake_studio.prelabel == {project: s.model_version}
    labeled_task = fake_studio.projects[project][0]["id"]
    assert labeled_task not in fake_studio.predictions
    assert sg.push_suggestions(day, studio, batch.batch_id) == 0  # never twice
    assert store.status(day, SMALL, AFTER_DAY)["batches"][0]["suggested"] == 8

    # Accepting every suggestion as is: the pull report sees them all kept.
    for task in fake_studio.projects[project][2:]:
        task["annotations"] = [
            {
                "id": task["id"] * 10,
                "result": fake_studio.predictions[task["id"]],
                "was_cancelled": False,
                "created_at": AFTER_DAY.isoformat(),
                "updated_at": AFTER_DAY.isoformat(),
                "lead_time": 3.0,
            }
        ]
    store.pull(day, studio, now=AFTER_DAY, run_id=RUN)
    pull = agr.suggestion_pull(day)
    assert pull["suggested"] == 8 and pull["tasks"]["sentiment"]["kept_all_suggested"] == 1.0
    assert pull["tasks"]["sentiment"]["pull"] is None  # nothing re-labeled yet

    # Re-labeling stays blind.
    relabel = day.execute(
        "INSERT INTO labeling.batches (pass, size, seed, strata, config_sha256, run_id) "
        "VALUES ('relabel', 1, 1, '{}', %s, %s) RETURNING batch_id",
        (SMALL.sha256, RUN),
    ).fetchone()
    assert relabel is not None
    with pytest.raises(sg.SuggestError, match="re-labeling stays blind"):
        sg.suggest_batch(day, s, relabel[0], run_id=RUN)


def test_region_helper_matches_suggestion_regions() -> None:
    assert sg.to_result({t.task.value: ["x"] for t in TASKS})[0] == region("sentiment", "x")
