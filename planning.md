# Research Plan

## Research Question
Can reviewer feedback, treated as a market-style budget signal that directs how an autonomous research agent allocates cycles across reading (TruthfulQA), coding/reasoning (GSM8K), and synthesis (HellaSwag) tasks, increase novelty-adjusted accuracy per cycle and help detect saturation in performance earlier than a naïve uniform scheduler?

## Background and Motivation
- Scaling experiments (e.g., Kosmos reports) observe near-linear growth in findings when cycles are allocated uniformly, but many ideas are low quality. Introducing a "picky reviewer" that only spends attention on promising ideas could prioritize high-yield directions sooner.
- Market analogies and critique loops (self-rewarding, self-critiquing LMs) suggest using scores as currency to steer search. Empirically validating that reviewer-driven budgets guide exploration/exploitation better than round-robin scheduling would ground that intuition.
- Understanding when performance saturates is critical for budgeting compute and human oversight. If reviewer scores expose diminishing returns earlier, we can reallocate effort sooner.

## Hypothesis Decomposition
1. **H1**: Reviewer feedback converted into a market signal (reward) improves novelty-adjusted accuracy per cycle relative to a uniform scheduler over the same cycle budget.
2. **H2**: The market scheduler highlights domain-dependent scaling behavior sooner. Specifically, regressions on the first K cycles predict the eventual plateau more accurately than naïve linear extrapolation from the uniform baseline.
3. **H3**: Reviewer signals differ by domain (reading vs coding vs synthesis), revealing heterogeneity that justifies adaptive allocation.

Independent variables: scheduling strategy (uniform vs reviewer-market), dataset/domain, cycle budget, reviewer weight α. Dependent variables: novelty-adjusted accuracy per cycle, raw accuracy, reviewer score trajectories, estimated saturation point.

## Proposed Methodology
### Approach
Construct a lightweight experiment harness where one LLM acts as the agent answering dataset prompts and another LLM instance (or differently prompted copy) acts as the reviewer. Reviewer output is translated into a scalar reward. Multi-armed bandit logic (Thompson Sampling) uses that reward to choose the next domain, mimicking market allocation. Compare against a deterministic uniform scheduler.

### Experimental Steps
1. **Data Curation**: Sample balanced mini-batches (e.g., 30 items each) from TruthfulQA (reading), GSM8K (reasoning/coding), and HellaSwag (synthesis). Reserve held-out subsets for repeated runs.
2. **LLM Setup**: Load a chat-tuned open-source LLM (TinyLlama-1.1B-Chat or Phi-2) via `transformers` for agent responses. Use identical weights with a reviewer prompt that scores novelty (1–5) and quality.
3. **Answer Evaluation**: Automatic correctness: multiple-choice label match for TruthfulQA/HellaSwag, numeric parse for GSM8K solutions (extract final number after `####`).
4. **Reviewer Signal**: Provide question, agent answer, and (for correctness) gold answer to reviewer? but to avoid leak, reviewer should not see gold label? but to evaluate accuracy, we can provide reference to have it critique? but for fairness, we might supply reference to calibrate? we need to decide: to mimic reviewer, we could provide gold answer? but then reviewer might simply check equality, replicating accuracy. Instead, we can describe rubric (e.g., "Rate correctness & novelty based on your best judgment; cite evidence"). We'll rely on dataset label for actual accuracy metric while reviewer provides independent novelty/quality signal.
5. **Schedulers**:
   - Uniform baseline: iterate over domains in repeating order; each cycle draws next unused question from that domain.
   - Market scheduler: maintain Beta priors for each domain; update with normalized reviewer reward; sample to pick next domain (Thompson). Also maintain depletion handling when domain's pool empties.
6. **Metrics Collection**: For each cycle, log domain, question ID, reviewer score, accuracy, novelty-adjusted accuracy = `accuracy * (1 + α * (score - 1)/4)` with α tuned (default 0.5). Save detailed JSON and CSV logs.
7. **Scaling Analysis**: Fit log-linear regressions of cumulative novelty-adjusted accuracy vs cycle index; evaluate prediction error of plateau vs actual final performance for both schedulers. Compare detection of diminishing returns by computing when derivative falls below threshold.
8. **Statistical Testing**: Run ≥3 seeds per scheduler (reshuffling question order & sampling randomness). Use paired t-tests (if normal) or Wilcoxon signed-rank on per-run aggregate metrics.

### Baselines
- **Uniform Round-Robin (RR)**: simple deterministic schedule; represents naïve linear extrapolation expectation.
- **Random Weighted Baseline**: optional ablation where domains chosen uniformly at random (without reviewer). Serves to check whether improvements come merely from randomness instead of reviewer-driven exploitation.

### Evaluation Metrics
- `Accuracy`: binary correctness per question; aggregated per domain.
- `Reviewer Score`: 1–5 Likert rating capturing novelty & persuasiveness.
- `Novelty-Adjusted Accuracy (NAA)`: defined above; primary outcome.
- `Cycle Efficiency`: NAA divided by cycle count.
- `Early Saturation Index`: difference between predicted plateau from first 10 cycles and realized final average.

### Statistical Analysis Plan
- Compute mean ± std of NAA per scheduler across seeds.
- For H1, test difference in mean NAA via paired t-test (α = 0.05). If Shapiro-Wilk rejects normality due to few seeds, fallback to Wilcoxon signed-rank.
- For H2, compare absolute error of plateau predictions between schedulers, again using paired tests.
- For H3, ANOVA or Kruskal-Wallis on reviewer scores across domains; follow with post-hoc Tukey/Wilcoxon.
- Report effect sizes: Cohen's d for NAA difference, η² for ANOVA.

## Expected Outcomes
- Market scheduler should allocate more cycles to domains where reviewer observes headroom, yielding higher cumulative NAA with same total cycles.
- Reviewer reward trajectories should show divergence that lets Thompson sampling focus on fewer saturated domains, flattening earlier and revealing saturation point sooner.
- Possible null outcome: small open-source LLM may provide noisy reviewer signals, leading to insignificant gains. Documented as limitation.

## Timeline and Milestones
| Phase | Task | Time (min) |
| --- | --- | --- |
| 0 | Resource gathering (done) | 20 |
| 1 | Planning document | 20 |
| 2 | Environment/data prep, sampler scripts | 30 |
| 3 | Scheduler + reviewer implementation | 60 |
| 4 | Run experiments (≥3 seeds × 60 cycles) | 60 |
| 5 | Analysis + visualization | 40 |
| 6 | Documentation + validation | 40 |
Buffer ~20% (~45 min) for debugging.

## Potential Challenges & Mitigations
- **LLM Quality**: TinyLlama/Phi-2 may struggle with GSM8K. Mitigate by constraining tasks to easier subset (filter by shorter solutions) and allowing chain-of-thought prompts.
- **Reviewer Reliability**: Same model scoring may correlate poorly with true novelty. Mitigate by calibrating prompt and smoothing scores with moving averages.
- **Compute Time**: CPU inference for >100 calls may be slow. Keep contexts short, limit tokens, and cache responses per question per seed.
- **Evaluation Noise**: GSM8K extraction errors; use regex to robustly parse final numbers and fallback to string comparison for cross-check.

## Success Criteria
- Successful if reviewer-market scheduler shows statistically significant improvement (p < 0.05) in NAA and reduces plateau prediction error vs baseline, with clear documentation of reviewer score heterogeneity. Even if hypotheses fail, success requires full pipeline, real model runs, reproducible logs, and transparent limitations.
