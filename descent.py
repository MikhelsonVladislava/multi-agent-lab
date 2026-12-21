"""Локальное уточнение допустимых квартирных назначений."""

from random import Random
from time import perf_counter

from auction import matches


DESCENTS = ("steepest", "stochastic", "first")


class Descent:
    def __init__(self, data, method, seed, quota_weight=0.001, limit=2000, step_limit=None):
        self.method, self.rng = method, Random(seed)
        self.quota_weight, self.limit = quota_weight, limit
        self.step_limit = step_limit
        self.flats = {f["id"]: f for f in data["flats"]}
        self.owners = {o["id"]: o for o in data["owners"]}
        self.quotas = {i["name"]: i["quota_area"] for i in data["institutions"]}
        coordinates = {(f["building"], f["floor"], f["column"]): f["id"] for f in self.flats.values()}
        self.adjacent = {}
        for (building, floor, column), flat_id in coordinates.items():
            cells = (
                (building - 1, floor, column), (building + 1, floor, column),
                (building, floor - 1, column), (building, floor + 1, column),
                (building, floor, column - 1), (building, floor, column + 1),
            )
            self.adjacent[flat_id] = [coordinates[cell] for cell in cells if cell in coordinates]
        self.calls = self.evaluations = self.improvements = 0
        self.steps = 0
        self.seconds = self.evaluation_seconds = self.gain = 0.0

    def refine(self, assignment):
        start = perf_counter()
        self.calls += 1
        used = set(assignment.values())
        spent = dict.fromkeys(self.quotas, 0)
        for owner_id, flat_id in assignment.items():
            spent[self.owners[owner_id]["institution"]] += self.flats[flat_id]["area"]
        evaluations = misses = 0
        candidates = None
        steps = 0
        while evaluations < self.limit and (self.step_limit is None or steps < self.step_limit):
            steps += 1
            if candidates is None:
                candidates = []
                for owner_id, old in sorted(assignment.items()):
                    owner = self.owners[owner_id]
                    institution = owner["institution"]
                    old_area = self.flats[old]["area"]
                    for new in self.adjacent[old]:
                        area_delta = self.flats[new]["area"] - old_area
                        if (new not in used and matches(owner, self.flats[new])
                                and spent[institution] + area_delta <= self.quotas[institution]):
                            candidates.append((owner_id, new, area_delta))
            if not candidates:
                break

            chosen = None
            if self.method == "stochastic":
                tested = [self.rng.choice(candidates)]
            elif self.method == "steepest" and evaluations + len(candidates) > self.limit:
                break
            else:
                tested = candidates
            for move in tested:
                at = perf_counter()
                improvement = self.quota_weight * move[2]
                self.evaluation_seconds += perf_counter() - at
                evaluations += 1
                if improvement > 0 and (chosen is None or move[2] > chosen[2]):
                    chosen = move
                    if self.method == "first":
                        break
                if evaluations == self.limit:
                    break
            if chosen is None:
                misses += 1
                if self.method != "stochastic" or misses >= 50:
                    break
                continue
            misses = 0
            owner_id, flat_id, area_delta = chosen
            used.remove(assignment[owner_id])
            used.add(flat_id)
            assignment[owner_id] = flat_id
            candidates = None
            spent[self.owners[owner_id]["institution"]] += area_delta
            self.gain += self.quota_weight * area_delta
            self.improvements += 1
        self.evaluations += evaluations
        self.steps += steps
        self.seconds += perf_counter() - start
        return assignment

    def metrics(self):
        return {
            "local_calls": self.calls, "local_evaluations": self.evaluations,
            "improvements": self.improvements, "local_gain": self.gain,
            "local_seconds": self.seconds, "evaluation_seconds": self.evaluation_seconds,
        }
