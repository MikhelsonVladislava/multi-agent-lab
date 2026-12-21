"""Tabu search и имитация отжига для распределения квартир."""

from math import exp
from random import Random
from time import perf_counter

from auction import matches, run_auction


def search(data, method, seed, *, iterations=10_000, tenure=10, sample_size=8,
           temperature=100, cooling=0.95, quota_weight=0.001, comparison_budget=10_000,
           descent=None, interval=100, initial_assignment=None, evaluation_limit=None,
           temperature_scale_override=None):
    rng = Random(seed)
    start = perf_counter()
    flats = {flat["id"]: flat for flat in data["flats"]}
    owners = {owner["id"]: owner for owner in data["owners"]}
    institutions = {item["name"]: item for item in data["institutions"]}
    if initial_assignment is None:
        initial = run_auction(data, quota_weight, method="greedy", seed=seed)
        assignments = {row["owner_id"]: row["flat_id"] for row in initial["rounds"]}
    else:
        assignments = initial_assignment.copy()
    occupied = set(assignments.values())
    spent = dict.fromkeys(institutions, 0)
    counts = dict.fromkeys(institutions, 0)
    for owner_id, flat_id in assignments.items():
        name = owners[owner_id]["institution"]
        spent[name] += flats[flat_id]["area"]
        counts[name] += 1
    candidates = {
        owner_id: [(flat_id, flat["area"]) for flat_id, flat in flats.items() if matches(owner, flat)]
        for owner_id, owner in owners.items()
    }
    weights = {owner_id: round(owner["weight"] * 10) for owner_id, owner in owners.items()}
    priority = sum(weights[owner_id] for owner_id in assignments)
    remaining = data["quota_area"] - sum(spent.values())
    current = best = priority / 10 - quota_weight * remaining
    initial_objective = current if initial_assignment is not None else initial["objective"]
    best_assignment = assignments.copy()
    best_at_budget = best
    evaluations = 1
    tabu_until = {}
    history = [{"iteration": 0, "evaluations": evaluations, "best": best, "current": current}]

    def neighbors():
        moves = []
        for owner_id, options in candidates.items():
            name = owners[owner_id]["institution"]
            old = assignments.get(owner_id)
            if old is None and counts[name] >= institutions[name]["commission_flats"]:
                continue
            old_area = flats[old]["area"] if old is not None else 0
            maximum_area = institutions[name]["quota_area"] - spent[name] + old_area
            moves.extend(
                (owner_id, new, area - old_area)
                for new, area in options if new not in occupied and area <= maximum_area
            )
        return moves

    moves = neighbors()
    temperature_scale = None
    if method == "annealing" and temperature_scale_override is not None:
        temperature_scale = temperature_scale_override
        current_temperature = temperature * temperature_scale
    elif method == "annealing":
        # Положительные изменения f в окрестности стартового решения.
        improvements = []
        for owner_id, _, area_delta in moves:
            delta = quota_weight * area_delta
            if owner_id not in assignments:
                delta += weights[owner_id] / 10
            if delta > 0:
                improvements.append(delta)
        evaluations += len(moves)
        temperature_scale = sum(improvements) / len(improvements) if improvements else 0.1
        current_temperature = temperature * temperature_scale

    total_evaluations = evaluations
    completed = improvements_count = 0
    for iteration in range(1, iterations + 1):
        if evaluation_limit is not None and (evaluations >= evaluation_limit or not moves):
            break
        completed = iteration
        chosen = None
        if moves:
            width = sample_size if method == "tabu" else 1
            if evaluation_limit is not None:
                width = min(width, evaluation_limit - evaluations)
            sampled = rng.sample(moves, min(width, len(moves)))
            for owner_id, new, area_delta in sampled:
                new_priority = priority + (weights[owner_id] if owner_id not in assignments else 0)
                value = new_priority / 10 - quota_weight * (remaining - area_delta)
                evaluations += 1
                if method == "tabu" and tabu_until.get((owner_id, new), 0) >= iteration and value <= best:
                    continue
                if chosen is None or value > chosen[0]:
                    chosen = (value, owner_id, new, area_delta, new_priority)

        if method == "annealing":
            if chosen and chosen[0] < current:
                if rng.random() >= exp((chosen[0] - current) / current_temperature):
                    chosen = None
            current_temperature = max(current_temperature * cooling, 1e-12)

        if chosen:
            current, owner_id, new, area_delta, priority = chosen
            old = assignments.get(owner_id)
            name = owners[owner_id]["institution"]
            if old is None:
                counts[name] += 1
            else:
                occupied.remove(old)
                if method == "tabu":
                    tabu_until[owner_id, old] = iteration + tenure
            assignments[owner_id] = new
            occupied.add(new)
            spent[name] += area_delta
            remaining -= area_delta
            if current > best:
                best = current
                best_assignment = assignments.copy()
                improvements_count += 1
            moves = neighbors()

        if descent is not None and iteration % interval == 0:
            refined = descent.refine(assignments.copy())
            if refined != assignments:
                for owner_id, new in refined.items():
                    old = assignments[owner_id]
                    if new != old:
                        difference = flats[new]["area"] - flats[old]["area"]
                        spent[owners[owner_id]["institution"]] += difference
                        remaining -= difference
                assignments = refined
                occupied = set(assignments.values())
                current = priority / 10 - quota_weight * remaining
                if current > best:
                    best, best_assignment = current, assignments.copy()
                    improvements_count += 1
                moves = neighbors()

        total_evaluations = evaluations + (descent.evaluations if descent is not None else 0)
        if total_evaluations <= comparison_budget:
            best_at_budget = best
        if iteration % 100 == 0 or iteration == iterations:
            history.append({
                "iteration": iteration, "evaluations": total_evaluations, "best": best, "current": current,
            })

    elapsed = perf_counter() - start
    area_by_institution = dict.fromkeys(institutions, 0)
    count_by_institution = dict.fromkeys(institutions, 0)
    violations = len(best_assignment) - len(set(best_assignment.values()))
    for owner_id, flat_id in best_assignment.items():
        owner, flat = owners[owner_id], flats[flat_id]
        name = owner["institution"]
        area_by_institution[name] += flat["area"]
        count_by_institution[name] += 1
        violations += not matches(owner, flat)
    violations += sum(
        area_by_institution[name] > item["quota_area"]
        or count_by_institution[name] > item["commission_flats"]
        for name, item in institutions.items()
    )
    deviation = sum(abs(item["quota_area"] - area_by_institution[name]) for name, item in institutions.items())
    return {
        "method": method,
        "algorithm_seed": seed,
        "iterations": completed,
        "parameters": (
            {"tenure": tenure, "sample_size": sample_size} if method == "tabu"
            else {"temperature": temperature, "cooling": cooling, "temperature_scale": temperature_scale}
        ),
        "objective": best,
        "initial_objective": initial_objective,
        "best_at_comparison_budget": best_at_budget,
        "comparison_budget": comparison_budget,
        "objective_evaluations": total_evaluations,
        "improvements": improvements_count,
        "elapsed_seconds": elapsed,
        "assigned": len(best_assignment),
        "unassigned": len(owners) - len(best_assignment),
        "violations": violations,
        "quota_deviation": deviation,
        "quota_penalty": quota_weight * deviation,
        "assignments": best_assignment,
        "history": history,
    }
