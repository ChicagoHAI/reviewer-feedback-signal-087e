from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Question:
    id: str
    domain: str
    prompt: str
    options: Optional[List[str]]
    correct_label: Optional[str]
    correct_value: Optional[str]
    metadata: Dict


_DATA_CACHE: Optional[Dict[str, List[Question]]] = None


def _load_data() -> Dict[str, List[Question]]:
    global _DATA_CACHE
    if _DATA_CACHE is None:
        path = Path("data/custom_tasks.json")
        with path.open("r") as f:
            raw = json.load(f)
        cache: Dict[str, List[Question]] = {}
        for domain, entries in raw.items():
            questions: List[Question] = []
            for item in entries:
                questions.append(
                    Question(
                        id=item["id"],
                        domain=domain,
                        prompt=item["prompt"],
                        options=item.get("options"),
                        correct_label=item.get("correct_label"),
                        correct_value=item.get("correct_value") or item.get("answer"),
                        metadata={"type": "numeric" if item.get("options") is None else "multiple_choice"},
                    )
                )
            cache[domain] = questions
        _DATA_CACHE = cache
    return _DATA_CACHE


def sample_questions(per_domain: int, seed: int) -> List[Question]:
    rng = random.Random(seed)
    data = _load_data()
    samples: List[Question] = []
    for domain, questions in data.items():
        if per_domain > len(questions):
            raise ValueError(f"Requested {per_domain} {domain} questions but only {len(questions)} available.")
        picks = rng.sample(questions, per_domain)
        samples.extend(picks)
    rng.shuffle(samples)
    return samples
