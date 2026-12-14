"""Tests for claim-level verifier evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evidencelens.errors import EvaluationError
from evidencelens.evaluate import evaluate_verifier, load_claim_dataset
from evidencelens.verify import ClaimAssessment, Verdict


class StubVerifier:
    def __init__(self, verdicts: list[Verdict]) -> None:
        self._verdicts = verdicts

    def verify(self, claims, evidence):  # type: ignore[no-untyped-def]
        return [
            ClaimAssessment(claim=claim, verdict=verdict)
            for claim, verdict in zip(claims, self._verdicts, strict=True)
        ]


def _payload() -> dict:
    return {
        "name": "claims",
        "answers": [
            {
                "id": "A1",
                "evidence": [
                    {"id": "E1", "text": "Model A reached 85% recall."},
                    {"id": "E2", "text": "Model B reached 95% recall."},
                ],
                "answer": "Model A reached 95% [E1]. Model B is faster [E2]. Something else.",
                "claims": [
                    {
                        "text": "Model A reached 95% [E1].",
                        "citations": ["E1"],
                        "label": "unsupported",
                    },
                    {
                        "text": "Model B is faster [E2].",
                        "citations": ["E2"],
                        "label": "supported",
                    },
                    {"text": "Something else.", "citations": [], "label": "unsupported"},
                ],
            }
        ],
    }


def _write(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "claims.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_claim_dataset(tmp_path: Path) -> None:
    dataset = load_claim_dataset(_write(tmp_path, _payload()))
    assert dataset.name == "claims"
    assert len(dataset.answers) == 1
    assert dataset.answers[0].claims[0].label is Verdict.UNSUPPORTED
    assert dataset.answers[0].evidence[1].text.startswith("Model B")


def test_invalid_label_is_rejected(tmp_path: Path) -> None:
    payload = _payload()
    payload["answers"][0]["claims"][0]["label"] = "maybe"
    with pytest.raises(EvaluationError):
        load_claim_dataset(_write(tmp_path, payload))


def test_unknown_citation_is_rejected(tmp_path: Path) -> None:
    payload = _payload()
    payload["answers"][0]["claims"][0]["citations"] = ["E999"]
    with pytest.raises(EvaluationError):
        load_claim_dataset(_write(tmp_path, payload))


def test_duplicate_answer_ids_rejected(tmp_path: Path) -> None:
    payload = _payload()
    payload["answers"].append(payload["answers"][0])
    with pytest.raises(EvaluationError):
        load_claim_dataset(_write(tmp_path, payload))


def test_evaluate_verifier_metrics(tmp_path: Path) -> None:
    dataset = load_claim_dataset(_write(tmp_path, _payload()))
    verifier = StubVerifier([Verdict.SUPPORTED, Verdict.SUPPORTED, Verdict.CONTRADICTED])
    report = evaluate_verifier(dataset, verifier)

    assert len(report.scores) == 3
    assert report.accuracy == pytest.approx(1 / 3)
    # supported: 1 TP, 1 FP, 0 FN -> F1 = 2 * .5 * 1 / 1.5
    assert report.per_verdict_f1["supported"] == pytest.approx(2 / 3)
    assert report.per_verdict_f1["contradicted"] == pytest.approx(0.0)
    assert report.per_verdict_f1["unsupported"] == pytest.approx(0.0)
    assert report.confusion["unsupported"]["contradicted"] == 1
    assert "macro F1" in report.to_markdown()
