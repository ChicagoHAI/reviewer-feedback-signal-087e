from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class SchedulerState:
    history: List[Dict] = field(default_factory=list)


class BaseScheduler:
    def __init__(self, domains: List[str], rng: random.Random):
        self.domains = domains
        self.rng = rng
        self.state = SchedulerState()

    def select_domain(self, available: List[str]) -> str:
        raise NotImplementedError

    def update(self, domain: str, reward: float) -> None:
        record = {"domain": domain, "reward": reward}
        self.state.history.append(record)


class UniformScheduler(BaseScheduler):
    def __init__(self, domains: List[str], rng: random.Random):
        super().__init__(domains, rng)
        self.pointer = 0

    def select_domain(self, available: List[str]) -> str:
        attempts = 0
        while attempts < len(self.domains):
            domain = self.domains[self.pointer % len(self.domains)]
            self.pointer = (self.pointer + 1) % len(self.domains)
            attempts += 1
            if domain in available:
                return domain
        return available[0]


class RandomScheduler(BaseScheduler):
    def select_domain(self, available: List[str]) -> str:
        return self.rng.choice(available)


class ThompsonScheduler(BaseScheduler):
    def __init__(self, domains: List[str], rng: random.Random):
        super().__init__(domains, rng)
        self.alpha: Dict[str, float] = {d: 1.0 for d in domains}
        self.beta: Dict[str, float] = {d: 1.0 for d in domains}

    def select_domain(self, available: List[str]) -> str:
        best_domain = available[0]
        best_sample = -1.0
        for domain in available:
            sample = self.rng.betavariate(self.alpha[domain], self.beta[domain])
            if sample > best_sample:
                best_sample = sample
                best_domain = domain
        return best_domain

    def update(self, domain: str, reward: float) -> None:
        super().update(domain, reward)
        reward = max(0.0, min(1.0, reward))
        self.alpha[domain] += reward
        self.beta[domain] += max(1e-3, 1.0 - reward)
