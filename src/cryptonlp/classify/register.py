"""The bake-off's registration: the rubric, the three hypotheses and their experiment packages,
appended to the ledger in one transaction, before the test posts are scored (claims P18).

- The rubric (``config/semif/rubric.toml``) as a ``rubric`` document, full text.
- H1 (SemIf not inferior to CryptoBERT in sentiment), H2 (Laya not inferior to SemIf) and H3
  (AutoTrust's JEV-9B not inferior to SemIf), confirmatory, with their analysis plan: the
  non-inferiority test, margin, level, Holm over the three, bootstrap, the CryptoBERT label
  mapping, the split, the fallback rule. H1 was called H4 in the code before the article's
  numbering changed (6 and 28 Nov 2026).
- One experiment package per hypothesis (``H1.bakeoff``, ``H2.bakeoff``, ``H3.bakeoff``), with
  the same fields:
  the code commit, the frozen labeled set, the SemIf spec (model revision, prompt hash,
  temperatures), the baselines' pinned revisions, the Laya package and checkpoint.

``cryptonlp classify bakeoff export --split test`` refuses until the three packages are in the
ledger with the SemIf, Laya and AutoTrust specs the config holds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg

from cryptonlp import ledger
from cryptonlp.classify.bakeoff import H1_PACKAGE, H2_PACKAGE, H3_PACKAGE, _sha256_file
from cryptonlp.classify.config import ClassifyConfig, _resolve
from cryptonlp.classify.errors import ClassifyError
from cryptonlp.schemas.common import Phase
from cryptonlp.schemas.ledger import (
    DataFile,
    Document,
    DocumentKind,
    ExperimentPackage,
    Hypothesis,
    HypothesisKind,
    Proposer,
)
from cryptonlp.settings import REPO_ROOT


# Verbatim from the proposal (Section 5.7), with the margin of config/classify.toml [h4] written
# with a decimal comma. Results quote them word for word.
def h1_statement(margin: float) -> str:
    return (
        "Em sentimento, o F1 macro do SemIf, após calibração, não é inferior ao do CryptoBERT "
        f"por mais de {margin:.2f}".replace(".", ",")
        + ", no conjunto de teste, com as duas plataformas reunidas."
    )


def h2_statement(margin: float) -> str:
    return (
        "Em sentimento, o F1 macro do Laya, após calibração, não é inferior ao do SemIf "
        f"por mais de {margin:.2f}".replace(".", ",")
        + ", no conjunto de teste, com as duas plataformas reunidas."
    )


def h3_statement(margin: float) -> str:
    return (
        "Em sentimento, o F1 macro do JEV-9B da AutoTrust, após calibração, não é inferior ao "
        f"do SemIf por mais de {margin:.2f}".replace(".", ",")
        + ", no conjunto de teste, com as duas plataformas reunidas."
    )


RUBRIC_KEY = "semif-rubric"


class RegistrationError(ClassifyError):
    pass


def commit_of(run_id: str) -> str:
    commit = run_id.split("-")[1]
    if commit == "nogit" or run_id.endswith("-dirty"):
        raise RegistrationError(
            "register from committed code: the package cites the commit (run ID " + run_id + ")"
        )
    return commit


def analysis_plan(config: ClassifyConfig) -> dict[str, Any]:
    h, fb, b = config.h4, config.fallback, config.bakeoff
    return {
        "estimand": "H1: macro F1 of SemIf minus macro F1 of CryptoBERT; H2: macro F1 of Laya "
        "minus macro F1 of SemIf; H3: macro F1 of AutoTrust's JEV-9B minus macro F1 of SemIf; "
        "sentiment, test split, Bluesky and Mastodon pooled, unweighted",
        "test": "non-inferiority, paired bootstrap over posts (percentile, one-sided)",
        "decision": "a hypothesis holds when the one-sided lower bound at level alpha exceeds "
        "-margin; with three hypotheses, Holm's step-down at the family level alpha (the smallest "
        "p-value against alpha / 3, the next against alpha / 2, the last against alpha)",
        "p_value": "(1 + #{bootstrap difference <= -margin}) / (replicates + 1)",
        "margin": h.margin,
        "alpha": h.alpha,
        "replicates": h.bootstrap,
        "seed": h.seed,
        "cryptobert_mapping": b.cryptobert.labels,
        "calibration": "one temperature per model and task, fitted on the 300-post calibration "
        "slice; it does not change macro F1",
        "split": "time split of the labeled set: the oldest posts calibrate (count in "
        "config/labeling.toml [split]), the rest are the test set",
        "secondary": "per-class precision, recall and F1, balanced accuracy, Brier score, ECE "
        "and latency per 1,000 posts, per platform, unweighted and re-weighted by strata, for "
        "SemIf, Wortega's OpenJev, Laya, AutoTrust's JEV-9B, CryptoBERT, FinBERT, VADER and the "
        "TF-IDF reference "
        "trained out of fold (descriptive)",
        "laya": "convaiinnovations/laya, English checkpoint, zero-shot; options keyed A, B, ...; "
        "score = log of its probability, floored at 5e-5; own temperature fitted like the others",
        "fallback_rule": {
            "scope": "per task, test split, Bluesky and Mastodon pooled, unweighted",
            "rules": [
                "another model scored on the task (not the TF-IDF reference) clearly beats SemIf: "
                "the one-sided lower bound "
                "at alpha of (its macro F1 - SemIf's), paired bootstrap over posts with the H4 "
                "replicates and seed, is above 0",
                f"SemIf's macro F1 is below {fb.min_macro_f1}",
                f"scam only: SemIf's recall of likely_scam is below {fb.min_scam_recall}",
            ],
            "alpha": fb.alpha,
            "min_macro_f1": fb.min_macro_f1,
            "min_scam_recall": fb.min_scam_recall,
            "then": "the task moves to a model fine-tuned on the Curator's labels; until then, "
            "the best model that clearly beat SemIf, else the best other model by macro F1",
        },
        "reproducibility": f"{b.repeat} test posts scored twice by SemIf; share of unchanged "
        "labels reported",
    }


def records(
    config: ClassifyConfig,
    *,
    labeled_set: Path,
    phase: Phase,
    run_id: str,
) -> tuple[Document, tuple[Hypothesis, Hypothesis, Hypothesis], dict[str, Any]]:
    """The rubric document, H1 and H2, and the packages' shared fields (each package's
    ``package_key`` and ``hypothesis_seq`` come later)."""
    if not config.h4.decided:
        raise RegistrationError(
            "config/classify.toml has h4.decided = false: choose the margin and the fallback "
            "threshold (both still proposals), then set decided = true"
        )
    if not labeled_set.exists():
        raise RegistrationError(f"{labeled_set} does not exist (`cryptonlp labeling freeze`)")
    document = Document.from_file(
        _resolve(config.semif.rubric),
        repo_root=REPO_ROOT,
        document_key=RUBRIC_KEY,
        kind=DocumentKind.RUBRIC,
        title="SemIf rubric: criteria and option descriptions for the four tasks",
        version=config.rubric.version,
        phase=phase,
        run_id=run_id,
    )
    plan = analysis_plan(config)
    h1, h2, h3 = (
        Hypothesis(
            hypothesis_key=key,
            kind=HypothesisKind.CONFIRMATORY,
            statement=statement,
            analysis_plan=plan,
            proposed_by=Proposer.RESEARCHER,
            phase=phase,
            run_id=run_id,
        )
        for key, statement in (
            ("H1", h1_statement(config.h4.margin)),
            ("H2", h2_statement(config.h4.margin)),
            ("H3", h3_statement(config.h4.margin)),
        )
    )
    shown = labeled_set.resolve()
    if shown.is_relative_to(REPO_ROOT):
        shown = shown.relative_to(REPO_ROOT)
    b = config.bakeoff
    package = {
        "description": "Classifier bake-off (H1, H2 and H3): SemIf, Wortega's OpenJev, Laya, "
        "AutoTrust's JEV-9B, CryptoBERT, FinBERT, VADER and the TF-IDF reference on the "
        "human-labeled test split",
        "code_commit": commit_of(run_id),
        "data": (DataFile(path=str(shown), sha256=_sha256_file(labeled_set)),),
        "model_revision": f"{config.semif.model}@{config.semif.revision}",
        "prompt_sha256": config.prompt_sha256,
        "config": {
            "semif_spec": config.semif_spec,
            "semif_version": config.semif_version,
            "chat_template_sha256": config.chat_template.sha256,
            "baselines": {
                name: getattr(b, name).model_dump(mode="json")
                for name in ("cryptobert", "finbert", "openjev", "laya", "autotrust")
            },
            "vader": "vaderSentiment, compound cut-offs 0.05",
            "tfidf": b.tfidf.model_dump(mode="json"),
            "h4": config.h4.model_dump(mode="json"),
            "fallback": config.fallback.model_dump(mode="json"),
        },
        "phase": phase,
        "run_id": run_id,
    }
    return document, (h1, h2, h3), package


def register(
    conn: psycopg.Connection,
    config: ClassifyConfig,
    *,
    labeled_set: Path,
    phase: Phase,
    run_id: str,
) -> list[ledger.Entry]:
    """Append the seven records in one transaction (all or none): the rubric, H1, H2, H3, then
    the package of each."""
    document, (h1, h2, h3), fields = records(
        config, labeled_set=labeled_set, phase=phase, run_id=run_id
    )
    version = f"{config.rubric.version}.{phase.value}"
    with conn.transaction():
        doc = ledger.append(conn, document)
        hyp1 = ledger.append(conn, h1)
        hyp2 = ledger.append(conn, h2)
        hyp3 = ledger.append(conn, h3)
        pkg1 = ledger.append(
            conn,
            ExperimentPackage(
                package_key=f"{H1_PACKAGE}.{version}", hypothesis_seq=hyp1.seq, **fields
            ),
        )
        pkg2 = ledger.append(
            conn,
            ExperimentPackage(
                package_key=f"{H2_PACKAGE}.{version}", hypothesis_seq=hyp2.seq, **fields
            ),
        )
        pkg3 = ledger.append(
            conn,
            ExperimentPackage(
                package_key=f"{H3_PACKAGE}.{version}", hypothesis_seq=hyp3.seq, **fields
            ),
        )
    return [doc, hyp1, hyp2, hyp3, pkg1, pkg2, pkg3]
