# Critique Markets for Discovery
Quick-turn study on whether reviewer-driven cycle allocation improves novelty-adjusted accuracy when compute is scarce.

## Findings
- Thompson Sampling over reviewer scores improved mean novelty-adjusted accuracy (NAA) by **~49%** vs. uniform scheduling under a 9-cycle budget.
- Random scheduling matched Thompson because the reviewer signal (self-confidence from log-probs) had limited variance—highlighting the need for richer critics.
- Cumulative NAA curves (`results/plots/cumulative_naa.png`) show the market scheduler focusing reward by cycle 8, while uniform needed the full budget.
- Domain allocation plot (`results/plots/domain_allocation.png`) confirms Thompson shifted cycles toward synthesis tasks after coding accuracy cratered.

## Reproducing
```bash
uv venv
source .venv/bin/activate
uv pip install -r <(uv pip compile pyproject.toml)
python run_experiments.py --per-domain 4 --seeds 11 19 31 --cycle-budget 9 --alpha 0.6 --force-refresh
python analysis/analyze_results.py
```
Artifacts land in `results/logs/`, `results/metrics.json`, and `results/plots/`.

## Structure
- `research_workspace/` – data sampler, LLM wrapper, schedulers, evaluation helpers.
- `run_experiments.py` – orchestrates sampling, LLM inference, and scheduling.
- `analysis/analyze_results.py` – creates aggregate metrics + plots.
- `data/custom_tasks.json` – synthetic benchmark (6 questions per domain).
- `REPORT.md` – detailed methodology & analysis.

See `REPORT.md` for full context, limitations, and next steps.
