from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List

import numpy as np

from research_workspace.experiment import (
    DOMAINS,
    SCHEDULERS,
    prepare_question_bank,
    run_scheduler,
)
from research_workspace.llm_agent import ChatModel, LLMConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reviewer-market experiments.")
    parser.add_argument("--per-domain", type=int, default=6, help="Questions per domain")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[11, 17, 29],
        help="Random seeds for sampling pools",
    )
    parser.add_argument("--alpha", type=float, default=0.6, help="Novelty weight")
    parser.add_argument(
        "--cycle-budget",
        type=int,
        default=None,
        help="Maximum cycles per seed (defaults to using every question)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Recompute question responses even if cache exists",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="HF model identifier",
    )
    return parser.parse_args()


def save_cycles(scheduler: str, seed: int, cycles: List[Dict]) -> Path:
    path = Path("results/logs") / f"{scheduler}_seed{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in cycles:
            f.write(json.dumps(row) + "\n")
    return path


def aggregate_metrics(logs: Dict[str, List[Dict]]) -> Dict:
    summary = {}
    for scheduler, cycles in logs.items():
        per_seed = {}
        for seed, records in cycles.items():
            naa = [r["novelty_adjusted_accuracy"] for r in records]
            review_scores = [r["review_score"] for r in records]
            accuracies = [r["accuracy"] for r in records]
            per_seed[seed] = {
                "naa_total": float(sum(naa)),
                "naa_per_cycle": float(np.mean(naa)),
                "accuracy": float(np.mean(accuracies)),
                "review_mean": float(np.mean(review_scores)),
            }
        summary[scheduler] = {
            "per_seed": per_seed,
            "naa_total_mean": float(mean(v["naa_total"] for v in per_seed.values())),
            "naa_per_cycle_mean": float(
                mean(v["naa_per_cycle"] for v in per_seed.values())
            ),
            "accuracy_mean": float(mean(v["accuracy"] for v in per_seed.values())),
        }
    return summary


def main() -> None:
    args = parse_args()
    config = LLMConfig(model_name=args.model_name)
    model = ChatModel(config=config)
    aggregated_logs: Dict[str, Dict[int, List[Dict]]] = {
        name: {} for name in SCHEDULERS
    }

    for seed in args.seeds:
        question_bank = prepare_question_bank(
            per_domain=args.per_domain,
            seed=seed,
            model=model,
            force=args.force_refresh,
        )
        for scheduler_name in SCHEDULERS:
            cycles = run_scheduler(
                scheduler_name=scheduler_name,
                question_bank=question_bank,
                seed=seed,
                alpha=args.alpha,
                max_cycles=args.cycle_budget,
            )
            save_cycles(scheduler_name, seed, cycles)
            aggregated_logs[scheduler_name][seed] = cycles

    summary = aggregate_metrics(aggregated_logs)
    metrics_path = Path("results") / "metrics.json"
    with metrics_path.open("w") as f:
        json.dump(summary, f, indent=2)

    metadata = {
        "domains": DOMAINS,
        "schedulers": list(SCHEDULERS.keys()),
        "seeds": args.seeds,
        "per_domain": args.per_domain,
        "alpha": args.alpha,
        "model_name": args.model_name,
        "cycle_budget": args.cycle_budget,
    }
    with (Path("results") / "config.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
