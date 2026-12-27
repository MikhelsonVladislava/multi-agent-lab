"""Свёрнутая квартирная задача, в которой рой подбирает настройки жадной выдачи."""

from random import Random
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np

from auction import evaluate_assignments, matches
from swarm import PSO, Problem


LOWER = np.array([0.0, 0.0, 0.5])
UPPER = np.array([0.02, 4.0, 2.0])
BASELINE = np.array([0.0, 4.0, 1.0])


class GreedyDecoder:
    def __init__(self, data, seed=42):
        self.data = data
        owners = {item["id"]: item for item in data["owners"]}
        flats = {item["id"]: item for item in data["flats"]}
        owner_ids, flat_ids = sorted(owners), sorted(flats)
        rng = Random(seed)
        rng.shuffle(owner_ids)
        rng.shuffle(flat_ids)
        self.owner_ids, self.flat_ids = owner_ids, flat_ids
        institutions = data["institutions"]
        self.quotas = np.array([i["quota_area"] for i in institutions])
        self.commissions = np.array([i["commission_flats"] for i in institutions])
        names = {item["name"]: i for i, item in enumerate(institutions)}
        self.institute = [names[owners[o]["institution"]] for o in owner_ids]
        self.weights = np.array([owners[o]["weight"] for o in owner_ids])
        self.areas = np.array([flats[f]["area"] for f in flat_ids])
        self.options = [
            np.array(sorted((i for i, f in enumerate(flat_ids) if matches(owners[o], flats[f])),
                            key=lambda i: self.areas[i]), dtype=int)
            for o in owner_ids
        ]
        self.option_areas = [self.areas[options] for options in self.options]
        self.scarcity = [len(options) for options in self.options]
        self.minimum_area = np.array([areas[0] if len(areas) else 0 for areas in self.option_areas])
        self.penalty = float(self.weights.sum() + 0.001 * self.quotas.sum() + 1)

    def decode(self, theta, assignments=False):
        quota_weight, violation_weight, status_scale = theta
        priority = status_scale * self.weights - quota_weight * self.minimum_area
        order = np.lexsort((np.arange(len(priority)), self.scarcity, -priority))
        available = np.ones(len(self.areas), dtype=bool)
        remaining = self.quotas.copy()
        slots = self.commissions.copy()
        weight = 0.0
        pairs = []
        for owner in order:
            options = self.options[owner]
            if not len(options):
                continue
            free = available[options]
            if not free.any():
                continue
            institute = self.institute[owner]
            areas = self.option_areas[owner]
            if quota_weight == 0 and violation_weight > status_scale * self.weights[owner]:
                if slots[institute] <= 0:
                    continue
                eligible = np.flatnonzero(free & (areas <= remaining[institute]))
                if not len(eligible):
                    continue
                choice = eligible[0]
            else:
                before = remaining[institute]
                gains = abs(before) - abs(before - areas)
                violations = (areas > before) | (slots[institute] <= 0)
                values = status_scale * self.weights[owner] + quota_weight * gains - violation_weight * violations
                choice = np.argmax(np.where(free, values, -np.inf))
                if values[choice] <= 0:
                    continue
            flat = options[choice]
            available[flat] = False
            remaining[institute] -= areas[choice]
            slots[institute] -= 1
            weight += self.weights[owner]
            if assignments:
                pairs.append((self.owner_ids[owner], self.flat_ids[flat]))
        if assignments:
            return pairs
        violations = np.count_nonzero((remaining < 0) | (slots < 0))
        return float(weight - 0.001 * abs(remaining).sum() - self.penalty * violations)

    def objective(self, points):
        return np.array([-self.decode(point) for point in points])


class ApartmentPSO(PSO):
    def initialize(self):
        positions = super().initialize()
        positions[0] = (BASELINE - LOWER) / (UPPER - LOWER)
        return positions


def optimize(data, iterations=200, seeds=range(42, 52), random_search=False):
    decoder = GreedyDecoder(data)
    baseline_pairs = decoder.decode(BASELINE, assignments=True)
    baseline = evaluate_assignments(data, baseline_pairs)
    problem = Problem(3, LOWER, UPPER, decoder.objective, "Квартиры")
    runs = []
    for seed in seeds:
        start = perf_counter()
        if random_search:
            rng = np.random.default_rng(seed)
            points = LOWER + rng.random((30 * (iterations + 1), 3)) * (UPPER - LOWER)
            points[0] = BASELINE
            scores = problem.f(points)
            index = scores.argmin()
            theta, score = points[index], scores[index]
            history = np.minimum.accumulate(scores.reshape(-1, 30).min(axis=1))[::10]
        else:
            theta, score, history = ApartmentPSO(problem, iters=iterations, seed=seed).run()
        elapsed = perf_counter() - start
        pairs = decoder.decode(theta, assignments=True)
        metrics = evaluate_assignments(data, pairs)
        assert not metrics["violations"] and np.isclose(metrics["objective"], -score)
        runs.append({
            **metrics, "seed": seed, "theta": theta.tolist(), "history": [-value for value in history],
            "elapsed_seconds": elapsed, "assignments": pairs,
        })
        print("Квартиры, seed", seed, "f", round(metrics["objective"], 4), flush=True)
    return {
        "baseline": baseline, "baseline_theta": BASELINE.tolist(), "bounds": [LOWER.tolist(), UPPER.tolist()],
        "iterations": iterations, "history_step": 10, "population": 30, "evaluations_per_run": 30 * (iterations + 1),
        "runs": runs,
        "summary": {
            "mean_f": mean(r["objective"] for r in runs),
            "median_f": median(r["objective"] for r in runs),
            "std_f": stdev(r["objective"] for r in runs),
            "best_f": max(r["objective"] for r in runs),
            "mean_seconds": mean(r["elapsed_seconds"] for r in runs),
            "mean_assigned": mean(r["assigned"] for r in runs),
            "mean_quota_deviation": mean(r["quota_deviation"] for r in runs),
            "mean_quota_penalty": mean(r["quota_penalty"] for r in runs),
            "violations": sum(r["violations"] for r in runs),
        },
    }
