"""Роевые методы непрерывной минимизации для лабораторной № 4."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Problem:
    dim: int
    lb: float
    ub: float
    f: Callable
    name: str


def sphere(x):
    return np.sum(x**2, axis=-1)


def rastrigin(x):
    return np.sum(x**2 + 20 * np.sin(np.pi * x)**2, axis=-1)


def rosenbrock(x):
    return np.sum(100 * (x[..., 1:] - x[..., :-1]**2)**2 + (1 - x[..., :-1])**2, axis=-1)


class Swarm:
    def __init__(self, problem, pop=30, iters=10000, seed=42):
        self.problem, self.pop, self.iters, self.seed = problem, pop, iters, seed

    def initialize(self):
        return self.rng.uniform(0, 1, (self.pop, self.problem.dim))

    def decode(self, positions):
        return self.problem.lb + positions * (self.problem.ub - self.problem.lb)

    def evaluate(self, positions):
        return np.asarray(self.problem.f(self.decode(positions)), dtype=float)

    def run(self):
        self.rng = np.random.default_rng(self.seed)
        positions = self.initialize()
        values = self.evaluate(positions)
        best = int(values.argmin())
        self.best_x, self.best_f = positions[best].copy(), float(values[best])
        history = [self.best_f]
        for step in range(1, self.iters + 1):
            progress = (step - 1) / max(1, self.iters - 1)
            positions = self.advance(positions, values, progress)
            values = self.evaluate(positions)
            best = int(values.argmin())
            if values[best] < self.best_f:
                self.best_x, self.best_f = positions[best].copy(), float(values[best])
            if step % 10 == 0 or step == self.iters:
                history.append(self.best_f)
        return self.decode(self.best_x), self.best_f, history


class PSO(Swarm):
    def __init__(self, problem, pop=30, iters=10000, seed=42, ring=False):
        super().__init__(problem, pop, iters, seed)
        self.ring = ring

    def initialize(self):
        positions = super().initialize()
        self.velocity = self.rng.uniform(-0.2, 0.2, positions.shape)
        self.personal = positions.copy()
        self.personal_f = np.full(self.pop, np.inf)
        indices = np.arange(self.pop)
        self.neighbors = np.stack(((indices - 1) % self.pop, indices, (indices + 1) % self.pop), axis=1)
        return positions

    def advance(self, positions, values, progress):
        improved = values < self.personal_f
        self.personal[improved] = positions[improved]
        self.personal_f[improved] = values[improved]
        leader = self.best_x
        if self.ring:
            indices = self.neighbors[np.arange(self.pop), self.personal_f[self.neighbors].argmin(axis=1)]
            leader = self.personal[indices]
        personal_random, social_random = self.rng.random((2, *positions.shape))
        self.velocity = np.clip(
            (0.9 - 0.5 * progress) * self.velocity
            + 2 * personal_random * (self.personal - positions)
            + 2 * social_random * (leader - positions), -0.2, 0.2
        )
        attempted = positions + self.velocity
        crossed = (attempted < 0) | (attempted > 1)
        self.velocity[crossed] *= -1
        return np.where(attempted < 0, -attempted, np.where(attempted > 1, 2 - attempted, attempted))


class ACO(Swarm):
    def __init__(self, problem, pop=30, iters=10000, seed=42, levels=50, evaporation=0.1, elite=5):
        super().__init__(problem, pop, iters, seed)
        self.levels, self.evaporation, self.elite = levels, evaporation, elite

    def initialize(self):
        self.pheromone = np.ones((self.problem.dim, self.levels))
        self.indices = self.rng.integers(self.levels, size=(self.pop, self.problem.dim))
        return self.indices / (self.levels - 1)

    def advance(self, positions, values, progress):
        self.pheromone *= 1 - self.evaporation
        winners = self.indices[np.argsort(values, kind="stable")[:self.elite]]
        for rank, ant in enumerate(winners, 1):
            self.pheromone[np.arange(self.problem.dim), ant] += 1 / rank
        # Небольшой нижний порог сохраняет вероятность исследования всех уровней.
        np.maximum(self.pheromone, 0.005, out=self.pheromone)
        cdf = self.pheromone.cumsum(axis=1)
        samples = self.rng.random((self.pop, self.problem.dim)) * cdf[:, -1]
        self.indices = (samples[..., None] >= cdf).sum(axis=-1)
        return self.indices / (self.levels - 1)


class GWO(Swarm):
    def advance(self, positions, values, progress):
        # Формула GWO чувствительна к сдвигу нуля. Сохраняем начало
        # координат исходной функции, оставляя масштаб нормированным.
        origin = -self.problem.lb / (self.problem.ub - self.problem.lb)
        shifted = positions - origin
        leaders = shifted[np.argsort(values, kind="stable")[:3], None, :]
        first, second = self.rng.random((2, 3, *positions.shape))
        a = 2 * (1 - progress)
        approaches = leaders - (2 * a * first - a) * abs(2 * second * leaders - shifted)
        return np.clip(approaches.mean(axis=0) + origin, 0, 1)


class GSA(Swarm):
    def initialize(self):
        positions = super().initialize()
        self.velocity = np.zeros_like(positions)
        return positions

    def advance(self, positions, values, progress):
        fit = values.max() - values
        masses = fit / fit.sum() if fit.sum() else np.full(self.pop, 1 / self.pop)
        displacement = positions[None, :, :] - positions[:, None, :]
        distance_sq = np.sum(displacement**2, axis=2)
        # В ускорении масса частицы i сокращается. Смягчение убирает сингулярность.
        gravity = np.exp(-20 * progress)
        factors = self.rng.random(distance_sq.shape) * masses[None, :] / (distance_sq + 0.01)**1.5
        acceleration = gravity * np.sum(factors[..., None] * displacement, axis=1)
        self.velocity = np.clip(self.rng.random(positions.shape) * self.velocity + acceleration, -0.2, 0.2)
        return np.clip(positions + self.velocity, 0, 1)
