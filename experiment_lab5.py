"""Сравнение финального и периодического локального уточнения."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

from auction import evaluate_assignments
from descent import DESCENTS, Descent
from genetic import run_genetic
from local_search import search


def summarize(runs):
    values = [run["objective"] for run in runs]
    summary = {f"mean_{key}": mean(run[key] for run in runs) for key in (
        "assigned", "quota_deviation", "quota_penalty", "elapsed_seconds", "local_seconds",
        "evaluation_seconds", "improvements", "local_calls", "local_evaluations",
        "objective_evaluations", "best_at_comparison_budget",
    )}
    return {
        **summary, "mean_f": mean(values), "median_f": median(values), "std_f": stdev(values),
        "best_f": max(values), "violations": sum(run["violations"] for run in runs),
        "worse_fraction": mean(run["objective"] < run["baseline_f"] - 1e-10 for run in runs),
        "mean_change": mean(run["objective"] - run["baseline_f"] for run in runs),
    }


def main():
    source = Path("data/var6.json")
    raw = source.read_bytes()
    data = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    lab2, lab3 = [json.loads(Path(f"results/lab{lab}-var6.json").read_bytes()) for lab in (2, 3)]
    assert lab2["data_sha256"] == lab3["data_sha256"] == digest
    annealing = max((g for g in lab2["configurations"] if g["method"] == "annealing"),
                    key=lambda group: group["summary"]["mean_f"])
    genetic = max(lab3["configurations"], key=lambda group: group["summary"]["mean_f"])
    assert abs(max(r["objective"] for r in annealing["runs"]) - lab2["best_observed_f"]) < 1e-10
    groups = []
    for host, group in (("annealing", annealing), ("genetic", genetic)):
        base_times = {}
        for mode, methods in (("none", ("none",)), ("final", DESCENTS), ("periodic", DESCENTS)):
            for method in methods:
                runs = []
                for base in group["runs"]:
                    seed = base["algorithm_seed"]
                    descent = Descent(data, method, seed)
                    budget = base["objective_evaluations"]
                    base_pairs = (
                        {int(owner): flat for owner, flat in base["assignments"].items()}
                        if host == "annealing" else dict(base["assignments"])
                    )
                    if mode == "periodic":
                        if host == "annealing":
                            trial = search(data, host, seed, descent=descent, comparison_budget=budget,
                                           iterations=base["iterations"], **group["parameters"])
                            assignment = trial["assignments"]
                        else:
                            trial = run_genetic(data, seed, descent=descent, comparison_budget=budget,
                                                generations=group["generations"], **group["parameters"])
                            assignment = dict(trial["assignments"])
                        elapsed = trial["elapsed_seconds"]
                        evaluations = trial["objective_evaluations"]
                        matched = trial["best_at_comparison_budget"]
                    else:
                        if mode == "none":
                            if host == "annealing":
                                trial = search(data, host, seed, iterations=base["iterations"], **group["parameters"])
                                assert trial["assignments"] == base_pairs
                            else:
                                trial = run_genetic(data, seed, generations=group["generations"], **group["parameters"])
                                assert dict(trial["assignments"]) == base_pairs
                            base_times[seed] = trial["elapsed_seconds"]
                        assignment = descent.refine(base_pairs) if mode == "final" else base_pairs
                        elapsed = base_times[seed] + descent.seconds
                        evaluations = budget + descent.evaluations
                        matched = base["objective"]
                    metrics = evaluate_assignments(data, assignment.items())
                    assert metrics["violations"] == 0
                    runs.append({
                        **metrics, **descent.metrics(), "seed": seed, "assignments": list(assignment.items()),
                        "elapsed_seconds": elapsed, "objective_evaluations": evaluations,
                        "baseline_f": base["objective"], "comparison_budget": budget,
                        "best_at_comparison_budget": matched,
                    })
                summary = summarize(runs)
                groups.append({"host": host, "mode": mode, "descent": method,
                               "parameters": group["parameters"], "runs": runs, "summary": summary})
                print(host, mode, method, round(summary["mean_f"], 5), flush=True)
    Path("results/lab5-var6.json").write_text(json.dumps({
        "data": str(source), "data_sha256": digest, "interval": 100, "groups": groups,
        "timing": {
            "final": "base_seconds + local_seconds",
            "periodic": "elapsed time of one integrated run",
            "evaluation_seconds": "score delta arithmetic and timer overhead, excluding neighbor construction and feasibility checks",
        },
    }, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
