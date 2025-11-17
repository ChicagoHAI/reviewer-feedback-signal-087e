from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from .data_utils import Question, sample_questions
from .evaluation import evaluate_answer, normalize_review_score, novelty_adjusted_accuracy
from .llm_agent import ChatModel
from .schedulers import RandomScheduler, ThompsonScheduler, UniformScheduler

DOMAINS = ["reading", "coding", "synthesis"]
SCHEDULERS = {
    "uniform": UniformScheduler,
    "random": RandomScheduler,
    "thompson": ThompsonScheduler,
}


def ensure_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def prepare_question_bank(
    per_domain: int,
    seed: int,
    model: ChatModel,
    cache_dir: str = "results/logs",
    force: bool = False,
) -> List[Dict]:
    """Sample and annotate questions for a particular seed."""
    cache_path = Path(cache_dir) / f"questions_seed{seed}.json"
    if cache_path.exists() and not force:
        with cache_path.open("r") as f:
            return json.load(f)

    questions: List[Question] = sample_questions(per_domain=per_domain, seed=seed)
    question_dicts: List[Dict] = []
    for q in questions:
        prediction = model.generate_answer(q)
        accuracy = 1 if evaluate_answer(q, prediction) else 0
        question_dicts.append(
            {
                "id": q.id,
                "domain": q.domain,
                "prompt": q.prompt,
                "options": q.options,
                "correct_label": q.correct_label,
                "correct_value": q.correct_value,
                "metadata": q.metadata,
                "seed": seed,
                "response": prediction,
                "accuracy": accuracy,
                "review_score": float(prediction["review_score"]),
            }
        )
    ensure_dir(cache_path)
    with cache_path.open("w") as f:
        json.dump(question_dicts, f, indent=2)
    return question_dicts


def _domain_queues(question_bank: List[Dict], seed: int) -> Dict[str, List[Dict]]:
    queues: Dict[str, List[Dict]] = {d: [] for d in DOMAINS}
    for record in question_bank:
        queues[record["domain"]].append(record)
    rng = random.Random(seed + 13)
    for queue in queues.values():
        rng.shuffle(queue)
    return queues


def run_scheduler(
    scheduler_name: str,
    question_bank: List[Dict],
    seed: int,
    alpha: float = 0.6,
    max_cycles: Optional[int] = None,
) -> List[Dict]:
    rng = random.Random(seed * 7919 + hash(scheduler_name) % 997)
    scheduler_cls = SCHEDULERS[scheduler_name]
    scheduler = scheduler_cls(DOMAINS, rng)
    queues = _domain_queues(question_bank, seed)
    indices = {domain: 0 for domain in DOMAINS}
    cycles: List[Dict] = []
    cycle_idx = 0

    def available_domains() -> List[str]:
        return [d for d in DOMAINS if indices[d] < len(queues[d])]

    while available_domains():
        avail = available_domains()
        domain = scheduler.select_domain(avail)
        q_idx = indices[domain]
        question = queues[domain][q_idx]
        indices[domain] += 1
        reward = normalize_review_score(question["review_score"])
        scheduler.update(domain, reward)
        naa = novelty_adjusted_accuracy(question["accuracy"], question["review_score"], alpha)
        cycle_idx += 1
        record = {
            "cycle": cycle_idx,
            "seed": seed,
            "scheduler": scheduler_name,
            "domain": domain,
            "question_id": question["id"],
            "accuracy": question["accuracy"],
            "review_score": question["review_score"],
            "reward": reward,
            "novelty_adjusted_accuracy": naa,
        }
        if cycles:
            record["cumulative_naa"] = cycles[-1]["cumulative_naa"] + naa
        else:
            record["cumulative_naa"] = naa
        cycles.append(record)
        if max_cycles is not None and cycle_idx >= max_cycles:
            break
    return cycles
