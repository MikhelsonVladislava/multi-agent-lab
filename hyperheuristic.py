"""Двухуровневый поиск квартирного распределения по §13.3."""

from collections import Counter
from math import log, sqrt
from random import Random
from time import perf_counter

from auction import evaluate_assignments, run_auction
from descent import Descent
from genetic import run_genetic
from local_search import search


METHODS = ("greedy", "tabu", "annealing", "genetic", "descent")
BLOCK_STEPS = 50
BUDGET = 20_000
UCB_EXPLORATION = 0.05


def apply_method(data, method, assignment, budget, steps, seed):
    """Вернуть назначение, число улучшений, оценок f и выполненных шагов."""
    if method == "greedy":
        trial = run_auction(data, method="greedy", seed=seed, initial_assignment=assignment)
        candidate = {item["owner_id"]: item["flat_id"] for item in trial["rounds"]}
        return candidate, 0, 1, 1
    if method == "descent":
        descent = Descent(data, "first", seed, limit=budget, step_limit=steps)
        return descent.refine(assignment.copy()), descent.improvements, descent.evaluations, descent.steps
    if method == "genetic":
        trial = run_genetic(data, seed, generations=steps, initial_assignment=assignment,
                            evaluation_limit=budget, mutation=0.15, crossover=0.60, elitism=0.05)
        return dict(trial["assignments"]), trial["improvements"], trial["objective_evaluations"], trial["history"][-1]["generation"]

    trial = search(data, method, seed, iterations=steps, initial_assignment=assignment,
                   evaluation_limit=budget, tenure=5, sample_size=16,
                   temperature=1000, cooling=0.90, temperature_scale_override=0.01)
    return trial["assignments"], trial["improvements"], trial["objective_evaluations"], trial["iterations"]


def run_hyperheuristic(data, seed, method="ucb", budget=BUDGET, initial=None):
    rng = Random(seed)
    start = perf_counter()
    has_initial = initial is not None
    if initial is None:
        greedy = run_auction(data, method="greedy", seed=seed)
        initial = {row["owner_id"]: row["flat_id"] for row in greedy["rounds"]}
        initial_metrics = greedy
    else:
        initial_metrics = evaluate_assignments(data, initial.items())
    assert initial_metrics["violations"] == 0
    best, quality = initial.copy(), initial_metrics["objective"]
    # Первая оценка относится к подготовленному исходному распределению.
    used = 1
    batches = []
    pulls = dict.fromkeys(METHODS, 0)
    reward = dict.fromkeys(METHODS, 0.0)
    blocked = set()
    stagnant = 0
    owner_rooms = Counter(owner["rooms"] for owner in data["owners"])
    flat_rooms = Counter(flat["rooms"] for flat in data["flats"])
    capacity = sum(min(count, flat_rooms[rooms]) for rooms, count in owner_rooms.items())

    while used < budget and (method != "greedy" or has_initial):
        if method == "ucb":
            eligible = [name for name in METHODS if name not in blocked
                        and (name != "descent" or stagnant >= BLOCK_STEPS)
                        and (name != "greedy" or len(best) < capacity)]
            if not eligible:
                break
            def index(name):
                return (
                    reward[name] / pulls[name] + UCB_EXPLORATION * sqrt(2 * log(sum(pulls.values()) + 1) / pulls[name])
                    if pulls[name] else float("inf")
                )
            selected = max(eligible, key=index)
            steps = BLOCK_STEPS
        else:
            selected = method
            steps = budget
        before = quality
        stagnant_before = stagnant
        spent = improvements = taken = 0
        attempts = 1
        for _ in range(attempts):
            candidate, improved, evaluations, ran = apply_method(
                data, selected, best, budget - used - spent, steps, rng.randrange(2**32),
            )
            spent += evaluations
            taken += ran
            candidate_metrics = evaluate_assignments(data, candidate.items())
            if not candidate_metrics["violations"] and candidate_metrics["objective"] > quality + 1e-10:
                best, quality = candidate, candidate_metrics["objective"]
                improved = max(1, improved)
            improvements += improved
        used += spent
        gain = quality - before
        pulls[selected] += 1
        reward[selected] += BLOCK_STEPS * gain / max(1, spent)
        if gain > 0:
            blocked.clear()
            stagnant = 0
        else:
            stagnant += taken
            if not spent:
                blocked.add(selected)
        batches.append({
            "method": selected, "steps": taken, "evaluations": spent, "total_evaluations": used,
            "before": before, "best_f": quality, "gain": gain, "improvements": improvements,
            "stagnation_before": stagnant_before,
            "arbiter_control_evaluations": 1,
        })
        if method != "ucb":
            break
    return {
        **evaluate_assignments(data, best.items()),
        "method": method, "seed": seed, "initial_f": initial_metrics["objective"],
        "initial_evaluations": 1, "objective_evaluations": used, "budget": budget,
        "arbiter_control_evaluations": len(batches) + 1,
        "elapsed_seconds": perf_counter() - start, "batches": batches,
        "assignments": list(best.items()),
    }
