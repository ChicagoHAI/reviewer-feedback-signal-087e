from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Optional

from .data_utils import Question


def _normalize_choice(choice: Optional[str]) -> Optional[str]:
    if choice is None:
        return None
    choice = choice.strip().upper()
    if choice and choice[0] in "ABCDE":
        return choice[0]
    return None


def _normalize_number(text: Optional[str]) -> Optional[Decimal]:
    if text is None:
        return None
    cleaned = text.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
        if match:
            try:
                return Decimal(match.group(0))
            except InvalidOperation:
                return None
    return None


def evaluate_answer(question: Question, prediction: dict) -> bool:
    """Return binary correctness for a prediction."""
    if question.metadata.get("type") == "numeric":
        pred_val = _normalize_number(prediction.get("predicted_value"))
        gold_val = _normalize_number(question.correct_value)
        if pred_val is None or gold_val is None:
            return False
        return abs(pred_val - gold_val) <= Decimal("0.01")
    else:
        pred_choice = _normalize_choice(prediction.get("predicted_choice"))
        gold_choice = _normalize_choice(question.correct_label)
        return pred_choice is not None and pred_choice == gold_choice


def normalize_review_score(score: float) -> float:
    clamped = max(1.0, min(5.0, float(score)))
    return (clamped - 1.0) / 4.0


def novelty_adjusted_accuracy(accuracy: float, score: float, alpha: float) -> float:
    if accuracy <= 0:
        return 0.0
    reward = 1.0 + alpha * normalize_review_score(score)
    return accuracy * reward
