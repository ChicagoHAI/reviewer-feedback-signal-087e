# Resource Notes

## Workspace Audit
- Checked repository root plus artifacts/, datasets/, papers/, results/. Only logs/ contained files (execution trace, research prompt). No datasets or planning materials were provided, so we must source everything ourselves.

## Literature & Method Leads
- **TruthfulQA (Lin et al., 2021)** – multi-choice benchmark for hallucination resistance. Relevant because it explicitly rewards truthful, novel statements, aligning with the "picky reviewer" framing. Source: https://arxiv.org/abs/2109.07958 (fetched via `curl` for abstract context).
- **GSM8K (Cobbe et al., 2021)** – grade-school math benchmark with step-by-step answers. Offers deterministic ground-truth for "coding/reasoning"-style cycles; gives us an automatic accuracy signal. Source: https://arxiv.org/abs/2110.14168.
- **HellaSwag (Zellers et al., 2019)** – challenging commonsense completion dataset capturing narrative synthesis difficulty. Provides a proxy for "synthesis" workloads where novelty and plausibility both matter.
- **Critique/Review Loops** – Surveyed web search (`duckduckgo reviewer feedback LLM`) for recent reviewer-signal work. No ready-made codebases surfaced, but papers on market-based alignment (e.g., LM self-rewarding, self-critiquing) suggest using explicit scoring loops and bandit-style allocation. We'll operationalize that idea with multi-armed bandits controlling dataset/category sampling.

## Dataset Recon
Used HuggingFace `datasets` (already installed with `uv add ...`). Verified downloads for each candidate:
- `truthful_qa` (`multiple_choice` config) – 817 validation questions with `mc1`/`mc2` answer sets. Sample entry inspected to confirm labels (exact string match). Fits "reading/factual" cycles.
- `gsm8k` (`main`) – 7,473 train + 1,319 test items. Each answer ends with `#### value`, enabling automatic correctness checks after parsing final number. Represents "coding/reasoning" heavy tasks.
- `hellaswag` – 39,905 train / 10,042 validation multiple-choice prompts capturing narrative continuation. We'll treat as "synthesis" tasks needing plausibility beyond memorization.

All datasets successfully loaded via:
```bash
source .venv/bin/activate && python - <<'PY'
from datasets import load_dataset
load_dataset('truthful_qa','multiple_choice')
load_dataset('gsm8k','main')
load_dataset('hellaswag')
PY
```
This satisfies the requirement to download and inspect actual data during Phase 0.

## Baseline & Method Candidates
- **Naïve Scheduler**: uniform round-robin sampling across the three task families with single-pass answering. Serves as the "linear extrapolation" baseline.
- **Reviewer-Market Scheduler**: treat reviewer scores as rewards in a multi-armed bandit (e.g., Thompson Sampling or UCB) where each "arm" is a task family (reading/coding/synthesis). Higher scores allocate more future cycles to that arm, representing exploration/exploitation trade-offs.
- **Reviewer Implementation**: need an LLM capable of qualitative scoring and novelty assessment. No API credentials detected in environment (`OPENROUTER_API_KEY` missing), so we'll benchmark accessible open-source chat LLMs (TinyLlama-1.1B or Phi-2) via `transformers`. We'll document the lack of premium APIs as a limitation and report actual model identifiers + sampling params.

## Evaluation Hooks & Metrics
- Automatic correctness from dataset labels (TruthfulQA multiple choice, GSM8K numeric parsing, HellaSwag label match).
- Reviewer novelty/quality scores (1-5) combined with binary accuracy to produce the "novelty-adjusted accuracy per cycle" metric: `accuracy * (1 + alpha * normalized_review_score)`.
- Detecting scaling behavior: track cumulative novelty-adjusted accuracy vs. cycles for each scheduler and fit simple log-linear regressions to infer saturation points, comparing to naïve linear extrapolation from first N cycles.

## Outstanding Needs
- Download or load a lightweight open-source instruction-tuned LLM plus tokenizer for both agent and reviewer roles (since hosted APIs unavailable). Candidate: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (≈2.7 GB) or `microsoft/phi-2` (2.7B). Need to profile CPU inference speed and, if required, use quantized `gguf` via `ctransformers`.
- Decide on reviewer scoring prompt template and novelty definition (likely referencing dataset question + model answer, asking reviewer to rate 1-5 for novelty and correctness evidence).
- Determine total cycle budget that fits within CPU + time constraints (likely 30-40 total generations with max 128 tokens each to keep runtime manageable).

This resource scan will inform planning (Phase 1) where we'll formalize the experimental design, prompts, and statistical tests.
