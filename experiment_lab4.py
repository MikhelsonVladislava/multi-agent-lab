"""Бенчмарк роевых методов и подбор параметров квартирного решателя."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

from swarm import ACO, GSA, GWO, PSO, Problem, rastrigin, rosenbrock, sphere


POPULATION = 30
BENCHMARK_ITERATIONS = 10_000
SEEDS = range(42, 72)
FUNCTIONS = (
    Problem(10, -5.12, 5.12, sphere, "Sphere"),
    Problem(10, -5.12, 5.12, rastrigin, "Rastrigin"),
    Problem(10, -5, 10, rosenbrock, "Rosenbrock"),
)
METHODS = (
    ("PSO", PSO, {}),
    ("ACO", ACO, {}),
    ("GWO", GWO, {}),
    ("GSA", GSA, {}),
    ("PSO ring", PSO, {"ring": True}),
)


def summarize(runs, key):
    values = [run[key] for run in runs]
    return {
        "mean_f": mean(values),
        "median_f": median(values),
        "std_f": stdev(values),
        "mean_seconds": mean(run["elapsed_seconds"] for run in runs),
    }


def benchmark(output, seeds=SEEDS):
    groups = []
    for problem in FUNCTIONS:
        for name, cls, options in METHODS:
            runs = []
            for seed in seeds:
                start = perf_counter()
                x, score, history = cls(problem, POPULATION, BENCHMARK_ITERATIONS, seed, **options).run()
                runs.append({
                    "seed": seed, "best_x": x.tolist(), "best_f": score, "history": history,
                    "elapsed_seconds": perf_counter() - start,
                })
            summary = summarize(runs, "best_f")
            summary["success_fraction"] = mean(run["best_f"] <= 1e-4 for run in runs)
            groups.append({"function": problem.name, "method": name, "runs": runs, "summary": summary})
            print(problem.name, name, summary["mean_f"], flush=True)
    data = {
        "population": POPULATION, "iterations": BENCHMARK_ITERATIONS, "history_step": 10,
        "evaluations_per_run": POPULATION * (BENCHMARK_ITERATIONS + 1), "groups": groups,
    }
    output.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    figure, axes = plt.subplots(3, 1, figsize=(7.7, 8), sharex=True, layout="constrained")
    floor = 1e-16
    steps = np.arange(0, BENCHMARK_ITERATIONS + 1, 10)
    for problem, axis in zip(FUNCTIONS, axes, strict=True):
        for group in groups:
            if group["function"] != problem.name:
                continue
            values = np.asarray([run["history"] for run in group["runs"]])
            average = values.mean(axis=0)
            half_width = 2.045 * values.std(axis=0, ddof=1) / np.sqrt(len(values))
            line, = axis.plot(steps, np.maximum(average, floor), label=group["method"])
            color = line.get_color()
            for trajectory in values:
                axis.plot(steps, np.maximum(trajectory, floor), color=color, alpha=0.07, linewidth=0.5)
            axis.fill_between(steps, np.maximum(average - half_width, floor),
                              np.maximum(average + half_width, floor), color=color, alpha=0.10)
        axis.set(title=problem.name, ylabel="Лучшее f (лог. шкала)", yscale="log")
        axis.grid(alpha=0.2)
    axes[0].legend(ncol=5, fontsize=8)
    axes[-1].set_xlabel("Итерация, шт.")
    figure.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(figure)


def apartments(source, output, random_search=False, seeds=range(42, 52)):
    from swarm_apartments import optimize
    raw = source.read_bytes()
    result = optimize(json.loads(raw), seeds=seeds, random_search=random_search)
    result["data"] = str(source)
    result["data_sha256"] = hashlib.sha256(raw).hexdigest()
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    if not random_search:
        plot_apartments(result, output.with_suffix(".png"))
    print("Квартиры", result["baseline"]["objective"], result["summary"]["mean_f"], flush=True)


def plot_apartments(result, output):
    figure, axis = plt.subplots(figsize=(7.7, 2.8), layout="constrained")
    values = np.asarray([run["history"] for run in result["runs"]])
    steps = np.arange(0, result["iterations"] + 1, result["history_step"])
    for history in values:
        axis.plot(steps, history, color="#17628c", alpha=0.15, linewidth=0.7)
    average = values.mean(axis=0)
    baseline = result["baseline"]["objective"]
    axis.plot(steps, average, color="#17628c", linewidth=1.8, label=f"PSO, итог {average[-1]:.3f}".replace(".", ","))
    axis.axhline(baseline, color="0.35", linestyle="--", label=f"Жадный, {baseline:.3f}".replace(".", ","))
    lower, upper = min(baseline, values.min()), max(baseline, values.max())
    margin = max(0.005, (upper - lower) * 0.15)
    axis.set(xlabel="Итерация, шт.", ylabel="Лучшее найденное f", xlim=(0, steps[-1]),
             ylim=(lower - margin, upper + margin))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axis.grid(alpha=0.2)
    axis.legend(loc="center right")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/var6.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--part", choices=("all", "benchmark", "apartments", "random"), default="all")
    args = parser.parse_args()
    output = Path("results")
    output.mkdir(exist_ok=True)
    if args.part in ("all", "benchmark"):
        benchmark(output / "lab4-benchmark.json", range(args.seed, args.seed + 30))
    if args.part in ("all", "apartments"):
        apartments(args.data, output / f"lab4-{args.data.stem}.json", seeds=range(args.seed, args.seed + 10))
    if args.part in ("all", "random"):
        apartments(args.data, output / f"lab4-{args.data.stem}-random.json", random_search=True,
                   seeds=range(args.seed, args.seed + 10))


if __name__ == "__main__":
    main()
