from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LOG_DIR = Path("results/logs")
PLOT_DIR = Path("results/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def load_logs() -> Dict[str, Dict[int, List[dict]]]:
    data: Dict[str, Dict[int, List[dict]]] = defaultdict(dict)
    for path in LOG_DIR.glob("*.jsonl"):
        scheduler, seed_part = path.stem.split("_seed")
        seed = int(seed_part)
        rows = []
        with path.open() as f:
            for line in f:
                rows.append(json.loads(line))
        data[scheduler][seed] = rows
    return data


def cumulative_frame(logs: Dict[str, Dict[int, List[dict]]]) -> pd.DataFrame:
    records = []
    for scheduler, seeds in logs.items():
        for seed, rows in seeds.items():
            cum = 0.0
            for row in rows:
                cum = row.get("cumulative_naa", cum + row["novelty_adjusted_accuracy"])
                records.append(
                    {
                        "scheduler": scheduler,
                        "seed": seed,
                        "cycle": row["cycle"],
                        "cumulative_naa": cum,
                    }
                )
    return pd.DataFrame.from_records(records)


def plot_cumulative(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 4))
    for scheduler, group in df.groupby("scheduler"):
        pivot = (
            group.groupby("cycle")["cumulative_naa"]
            .mean()
            .sort_index()
        )
        plt.plot(pivot.index, pivot.values, label=scheduler)
    plt.xlabel("Cycle")
    plt.ylabel("Cumulative NAA (avg over seeds)")
    plt.title("Cycle Efficiency by Scheduler")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "cumulative_naa.png", dpi=200)
    plt.close()


def plot_domain_allocation(logs: Dict[str, Dict[int, List[dict]]]) -> None:
    domain_counts = []
    for scheduler, seeds in logs.items():
        counts = defaultdict(int)
        for rows in seeds.values():
            for row in rows:
                counts[row["domain"]] += 1
        total = sum(counts.values())
        for domain, count in counts.items():
            domain_counts.append(
                {
                    "scheduler": scheduler,
                    "domain": domain,
                    "share": count / total if total else 0.0,
                }
            )
    df = pd.DataFrame(domain_counts)
    plt.figure(figsize=(6, 4))
    pivot = df.pivot(index="domain", columns="scheduler", values="share")
    pivot.plot(kind="bar")
    plt.ylabel("Allocation Share")
    plt.title("Domain Allocation")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "domain_allocation.png", dpi=200)
    plt.close()


def save_detailed_metrics(logs: Dict[str, Dict[int, List[dict]]]) -> None:
    detailed = {}
    for scheduler, seeds in logs.items():
        per_seed = []
        for seed, rows in seeds.items():
            naa = float(sum(r["novelty_adjusted_accuracy"] for r in rows))
            accuracy = float(np.mean([r["accuracy"] for r in rows]))
            review = float(np.mean([r["review_score"] for r in rows]))
            per_seed.append({"seed": seed, "naa": naa, "accuracy": accuracy, "review": review})
        detailed[scheduler] = per_seed
    with open("results/metrics_detailed.json", "w") as f:
        json.dump(detailed, f, indent=2)


def main() -> None:
    logs = load_logs()
    df = cumulative_frame(logs)
    plot_cumulative(df)
    plot_domain_allocation(logs)
    save_detailed_metrics(logs)


if __name__ == "__main__":
    main()
