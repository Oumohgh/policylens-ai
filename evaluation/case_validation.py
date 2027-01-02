"""Validate evaluation splits independently of model dependencies."""

import unicodedata


def question_key(question: str) -> str:
    """Normalize case, Unicode compatibility forms, and whitespace."""
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def validate_disjoint_questions(evaluation_cases: list[dict], calibration_cases: list[dict]) -> None:
    """Reject exact normalized questions reused to tune and measure retrieval."""
    evaluation = {question_key(row["question"]) for row in evaluation_cases}
    calibration = {question_key(row["question"]) for row in calibration_cases}
    if evaluation & calibration:
        raise ValueError("Calibration and evaluation must not share normalized questions.")
