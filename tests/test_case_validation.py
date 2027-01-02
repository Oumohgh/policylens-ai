import json
from pathlib import Path

import pytest

from evaluation.case_validation import validate_disjoint_questions


def test_normalized_calibration_overlap_rejected():
    evaluation = [{"question": "What is the meal limit?"}]
    calibration = [{"question": "  WHAT   is the meal limit？  "}]
    with pytest.raises(ValueError, match="must not share"):
        validate_disjoint_questions(evaluation, calibration)


def test_distinct_questions_can_share_relevant_documents():
    evaluation = [{"question": "What is the meal limit?", "relevant": ["meals.txt"]}]
    calibration = [{"question": "Are receipts required?", "relevant": ["meals.txt"]}]
    validate_disjoint_questions(evaluation, calibration)


def test_supplied_evaluation_and_calibration_fixtures_are_disjoint():
    root = Path(__file__).resolve().parents[1] / "evaluation"
    evaluation = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    calibration = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
    validate_disjoint_questions(evaluation, calibration)
