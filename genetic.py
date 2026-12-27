"""Генетический алгоритм распределения квартир с позиционными хромосомами."""

from math import ceil, isclose
from time import perf_counter

import numpy as np

from auction import evaluate_assignments, matches, run_auction


def convergence_metrics(history):
    final = history[-1]["best_so_far"]
    record = next(point for point in history if abs(point["best_so_far"] - final) <= 1e-8)
    window = 20
    plateau = next((end["generation"] for start, end in zip(history, history[window:])
                    if end["best_so_far"] - start["best_so_far"]
                    < 0.01 * max(abs(start["best_so_far"]), 1e-12)), None)
    return {"first_record_generation": record["generation"],
            "first_record_seconds": record["seconds"], "first_plateau_generation": plateau}


def population_scores(population, weights, areas, membership, quotas, commissions, quota_weight, penalty):
    assigned = population >= 0
    spent = areas[population] @ membership
    counts = assigned.astype(int) @ membership
    quota_violations = (spent > quotas) | (counts > commissions)
    ordered = np.sort(population, axis=1)
    duplicates = ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).sum(axis=1)
    violations = duplicates + quota_violations.sum(axis=1)
    deviation = abs(spent - quotas).sum(axis=1)
    score = assigned @ weights - quota_weight * deviation - penalty * violations
    return score, violations


def run_genetic(data, seed, *, population_size=60, generations=299, mutation=0.05,
                crossover=0.9, elitism=0.05, memory=0, quota_weight=0.001,
                descent=None, interval=100, comparison_budget=None,
                initial_assignment=None, evaluation_limit=None):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    owners = sorted(data["owners"], key=lambda owner: (-owner["weight"], owner["id"]))
    flats = sorted(data["flats"], key=lambda flat: (flat["building"], flat["floor"], flat["column"], flat["id"]))
    institutions = data["institutions"]
    areas = np.array([flat["area"] for flat in flats] + [0])
    quotas = np.array([item["quota_area"] for item in institutions])
    commissions = np.array([item["commission_flats"] for item in institutions])
    weights = np.array([owner["weight"] for owner in owners])
    institution_index = {item["name"]: i for i, item in enumerate(institutions)}
    owner_institutions = np.array([institution_index[owner["institution"]] for owner in owners])
    membership = np.eye(len(institutions), dtype=int)[owner_institutions]
    allowed = [np.array([i for i, flat in enumerate(flats) if matches(owner, flat)], dtype=int) for owner in owners]
    mutable = [i for i, options in enumerate(allowed) if len(options)]
    floor_boundaries = [
        i for i, (left, right) in enumerate(zip(flats, flats[1:]), 1)
        if (left["building"], left["floor"]) != (right["building"], right["floor"])
    ]
    # Первое нарушение должно стоить дороже любого выигрыша в исходной оценке.
    penalty = float(weights.sum() + quota_weight * (areas.sum() + quotas.sum()) + 1)

    population = np.full((population_size, len(owners)), -1, dtype=int)
    flat_index = {flat["id"]: i for i, flat in enumerate(flats)}
    if initial_assignment is None:
        seed_solution = run_auction(data, quota_weight, method="greedy", seed=seed)
        initial_assignment = {row["owner_id"]: row["flat_id"] for row in seed_solution["rounds"]}
    greedy = {owner_id: flat_index[flat_id] for owner_id, flat_id in initial_assignment.items()}
    population[0] = [greedy.get(owner["id"], -1) for owner in owners]
    for chromosome in population[1:]:
        used = np.zeros(len(flats), dtype=bool)
        remaining = quotas.copy()
        slots = commissions.copy()
        for i in rng.permutation(len(owners)):
            name = owner_institutions[i]
            options = allowed[i]
            eligible = options[~used[options] & (areas[options] <= remaining[name])]
            if slots[name] and len(eligible):
                flat = rng.choice(eligible)
                chromosome[i] = flat
                used[flat] = True
                remaining[name] -= areas[flat]
                slots[name] -= 1

    elite_count = ceil(elitism * population_size)
    archive = {}
    best_score = -np.inf
    history = []
    best_at_budget = None
    evaluated = improvements = 0
    for generation in range(generations + 1):
        if evaluation_limit is not None:
            population = population[:evaluation_limit - evaluated]
        scores, violations = population_scores(population, weights, areas, membership, quotas, commissions, quota_weight, penalty)
        evaluated += len(population)
        ranking = np.argsort(-scores, kind="stable")
        leader = ranking[0]
        if descent is not None and generation and generation % interval == 0 and not violations[leader]:
            before = descent.gain
            assignment = {
                owner["id"]: flats[flat]["id"] for owner, flat in zip(owners, population[leader]) if flat >= 0
            }
            refined = descent.refine(assignment)
            population[leader] = [flat_index[refined[owner["id"]]] if owner["id"] in refined else -1
                                  for owner in owners]
            scores[leader] += descent.gain - before
        if scores[leader] > best_score:
            if generation and scores[leader] - best_score > 1e-10:
                improvements += 1
            best_score = float(scores[leader])
            best_chromosome = population[leader].copy()
        evaluations = evaluated + (descent.evaluations if descent is not None else 0)
        if comparison_budget is not None and evaluations <= comparison_budget:
            best_at_budget = best_score
        history.append({
            "generation": generation,
            "best": float(scores[leader]),
            "best_so_far": best_score,
            "mean": float(scores.mean()),
            "variance": float(scores.var()),
            "diversity": len(np.unique(population, axis=0)) / len(population),
            "feasible": int(np.count_nonzero(violations == 0)),
            "seconds": perf_counter() - start,
        })
        if generation == generations or (evaluation_limit is not None and evaluated >= evaluation_limit):
            break

        elite = population[ranking[:elite_count]]
        remembered = []
        if memory:
            if generation and generation % 10 == 0:
                remembered = list(archive)
            archive.update({tuple(population[i]): scores[i] for i in ranking[:memory]})
            archive = dict(sorted(archive.items(), key=lambda item: -item[1])[:memory])

        count = population_size - elite_count - len(remembered)
        tournaments = rng.integers(population_size, size=(2, count, 3))
        winners = np.take_along_axis(tournaments, scores[tournaments].argmax(axis=2, keepdims=True), axis=2)
        left, right = population[winners[:, :, 0]]
        children = left.copy()
        if floor_boundaries:
            mixing = rng.random(count) < crossover
            cuts = rng.choice(floor_boundaries, size=int(mixing.sum()))[:, None]
            left_genes = left[mixing]
            right_genes = right[mixing]
            children[mixing] = np.where(
                (left_genes >= 0) & (left_genes < cuts), left_genes,
                np.where(right_genes >= cuts, right_genes, -1),
            )
        if mutable:
            for index in np.flatnonzero(rng.random(count) < mutation):
                owner = rng.choice(mutable)
                options = allowed[owner]
                options = options[options != children[index, owner]]
                if len(options):
                    children[index, owner] = rng.choice(options)
        population = np.concatenate((elite, children, np.asarray(remembered, dtype=int).reshape(-1, len(owners))))

    pairs = [(owner["id"], flats[flat]["id"]) for owner, flat in zip(owners, best_chromosome) if flat >= 0]
    metrics = evaluate_assignments(data, pairs, quota_weight)
    assert metrics["violations"] == 0 and isclose(metrics["objective"], best_score)
    # Первое поколение, после которого оставшийся прирост меньше 1% итогового f.
    convergence = next(point for point in history if best_score - point["best_so_far"] < 0.01 * max(abs(best_score), 1e-12))
    return {
        "method": "genetic",
        "algorithm_seed": seed,
        **metrics,
        "objective_evaluations": evaluations,
        "improvements": improvements,
        "best_at_comparison_budget": best_at_budget,
        "elapsed_seconds": perf_counter() - start,
        "convergence_generation": convergence["generation"],
        "convergence_seconds": convergence["seconds"],
        **convergence_metrics(history),
        "final_feasible": history[-1]["feasible"],
        "assignments": pairs,
        "history": history,
    }
