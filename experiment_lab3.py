"""Эксперименты 3A-1–3A-4 на фиксированном наборе квартир."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib.pyplot as plt
import numpy as np

from genetic import run_genetic


SEEDS = range(42, 52)
BUDGET = 18_000
BASE = {"population_size": 60, "mutation": 0.05, "crossover": 0.9, "elitism": 0.05, "memory": 0}


def summarize(runs):
    objectives = [r["objective"] for r in runs]
    summary = {
        f"mean_{field}": mean(r[field] for r in runs)
        for field in ("assigned", "quota_deviation", "quota_penalty", "elapsed_seconds", "final_feasible",
                      "convergence_generation", "convergence_seconds")
    }
    return {
        **summary,
        "mean_first_record_generation": mean(r["first_record_generation"] for r in runs),
        "mean_first_record_seconds": mean(r["first_record_seconds"] for r in runs),
        "plateau_window": 20,
        "plateau_runs": sum(r["first_plateau_generation"] is not None for r in runs),
        "mean_f": mean(objectives),
        "median_f": median(objectives),
        "std_f": stdev(objectives),
        "best_f": max(objectives),
        "violations": sum(r["violations"] for r in runs),
    }


def plot(groups, output):
    figure, axes = plt.subplots(3, 1, figsize=(7.7, 7.5), sharex=True, layout="constrained")
    labels = ("Лучшая особь поколения", "Средняя приспособленность", "Дисперсия приспособленности")
    for group, color in zip(groups, ("#17628c", "#ad4e28", "#3b7756"), strict=True):
        params = group["parameters"]
        label = f"Элитизм {params['elitism']:.0%}, память {params['memory']}"
        for ax, field, ylabel in zip(axes, ("best", "mean", "variance"), labels, strict=True):
            values = np.array([[point[field] for point in r["history"]] for r in group["runs"]])
            for trajectory in values:
                ax.plot(trajectory, color=color, alpha=0.11, linewidth=0.65)
            ax.plot(values.mean(axis=0), color=color, label=label, linewidth=1.5)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(alpha=0.18)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[-1].set_xlabel("Поколение, шт.")
    seeds = [run["algorithm_seed"] for run in groups[0]["runs"]]
    figure.suptitle(f"Популяция 60, $p_m$ = 0,05, $p_c$ = 0,90, сиды {min(seeds)}–{max(seeds)}")
    figure.savefig(output, dpi=190)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/example.json"))
    parser.add_argument("--output", type=Path, default=Path("results/lab3-example.json"))
    parser.add_argument("--seed", type=int, default=SEEDS.start)
    args = parser.parse_args()
    seeds = range(args.seed, args.seed + len(SEEDS))
    content = args.data.read_bytes()
    data = json.loads(content)
    sweeps = {
        "3A-1": [{"population_size": size} for size in (30, 60, 120, 240)],
        "3A-2": [{"mutation": pm, "crossover": pc} for pm, pc in product((0.01, 0.05, 0.15), (0.6, 0.9))],
        "3A-3": [{"elitism": rate} for rate in (0, 0.01, 0.05)],
        "3A-4": [{"memory": size} for size in (0, 3)],
    }
    records = {}
    groups = {}
    for experiment, variants in sweeps.items():
        groups[experiment] = []
        for overrides in variants:
            parameters = {**BASE, **overrides}
            key = tuple(parameters.values())
            if key not in records:
                generations = BUDGET // parameters["population_size"] - 1
                runs = [run_genetic(data, seed, generations=generations, **parameters) for seed in seeds]
                records[key] = {"parameters": parameters, "generations": generations, "summary": summarize(runs), "runs": runs}
                print(experiment, parameters, round(records[key]["summary"]["mean_f"], 5), flush=True)
            index = list(records).index(key)
            groups[experiment].append(index)

    configurations = list(records.values())
    result = {
        "data": str(args.data),
        "data_sha256": hashlib.sha256(content).hexdigest(),
        "seeds": list(seeds),
        "evaluation_budget": BUDGET,
        "experiments": groups,
        "configurations": configurations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    graph = [configurations[i] for i in (*groups["3A-4"], groups["3A-3"][0])]
    plot(graph, args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
