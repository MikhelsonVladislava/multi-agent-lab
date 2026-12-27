"""Эксперимент §9.4 на малом примере из главы 5."""

import argparse
import hashlib
import json
from itertools import product
from math import isclose, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, stdev

import matplotlib.pyplot as plt

from auction import run_auction
from local_search import search


SEEDS = range(42, 52)
ITERATIONS = 10_000
COMPARISON_BUDGET = 10_000


def summarize(runs, best_known):
    objectives = [run["objective"] for run in runs]
    return {
        "runs": len(runs),
        "mean_f": mean(objectives),
        "median_f": median(objectives),
        "std_f": stdev(objectives),
        "best_f": max(objectives),
        "best_known_fraction": mean(isclose(value, best_known) for value in objectives),
        "mean_elapsed_seconds": mean(run["elapsed_seconds"] for run in runs),
        "median_elapsed_seconds": median(run["elapsed_seconds"] for run in runs),
        "std_elapsed_seconds": stdev(run["elapsed_seconds"] for run in runs),
        "mean_assigned": mean(run["assigned"] for run in runs),
        "mean_quota_deviation": mean(run["quota_deviation"] for run in runs),
        "mean_quota_penalty": mean(run["quota_penalty"] for run in runs),
        "violations": sum(run["violations"] for run in runs),
        "mean_evaluations": mean(run["objective_evaluations"] for run in runs),
        "mean_f_at_comparison_budget": mean(run["best_at_comparison_budget"] for run in runs),
    }


def plot_convergence(groups, baseline, quota_area, output):
    figure, axes = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axes.axhline(baseline, color="0.35", linestyle="--", label="Жадный, среднее")
    for group, color in zip(groups, ("#1664a1", "#b14e20"), strict=True):
        histories = [run["history"] for run in group["runs"]]
        steps = [point["iteration"] for point in histories[0]]
        values = list(zip(*([point["best"] for point in history] for history in histories), strict=True))
        averages = [mean(points) for points in values]
        half_widths = [2.262 * stdev(points) / sqrt(len(points)) for points in values]
        for history in histories:
            axes.plot(steps, [point["best"] for point in history], color=color, alpha=0.15, linewidth=0.7)
        parameters = ", ".join(f"{key}={value:g}" for key, value in group["parameters"].items())
        title = "Tabu" if group["method"] == "tabu" else "Отжиг"
        axes.plot(steps, averages, color=color, label=f"{title} ({parameters})")
        axes.fill_between(steps, [m - w for m, w in zip(averages, half_widths)],
                          [m + w for m, w in zip(averages, half_widths)], color=color, alpha=0.19)
    axes.set(xlabel="Итерация, шт.", ylabel="Лучшее найденное значение f")
    area = f"{quota_area:,}".replace(",", " ")
    seeds = [run["algorithm_seed"] for run in groups[0]["runs"]]
    axes.set_title(f"R = {area} м², сиды {min(seeds)}–{max(seeds)}\nСредние и 95%-е доверительные интервалы")
    axes.grid(alpha=0.2)
    axes.legend(fontsize=8, loc="lower right")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/example.json"))
    parser.add_argument("--output", type=Path, default=Path("results/lab2-example.json"))
    parser.add_argument("--seed", type=int, default=SEEDS.start)
    parser.add_argument("--timing-only", action="store_true", help="Повторный хронометраж шести конфигураций tabu")
    parser.add_argument("--resume-timing", action="store_true", help="Продолжить сохранённую серию хронометража")
    args = parser.parse_args()
    if args.resume_timing and not args.timing_only:
        parser.error("--resume-timing используется вместе с --timing-only.")
    seeds = range(args.seed, args.seed + len(SEEDS))
    content = args.data.read_bytes()
    data = json.loads(content)
    if args.timing_only:
        output = args.output.with_name(args.output.stem + "-timing.json")
        if output.exists() and not args.resume_timing:
            parser.error(f"{output} уже существует. Выберите новый --output или добавьте --resume-timing.")
        if args.resume_timing and not output.exists():
            parser.error(f"Для возобновления нужен файл {output}.")
        benchmark_tabu_timing(data, hashlib.sha256(content).hexdigest(), args.seed,
                              output, resume=args.resume_timing)
        return
    groups = []
    baseline = [run_auction(data, method="greedy", seed=seed) for seed in seeds]
    for run in baseline:
        run["best_at_comparison_budget"] = run["objective"]
    groups.append({"method": "greedy", "parameters": {}, "runs": baseline})
    configurations = [
        ("annealing", {"temperature": temperature, "cooling": cooling})
        for temperature, cooling in product((10, 100, 1000), (0.90, 0.95, 0.99))
    ] + [
        ("tabu", {"tenure": tenure, "sample_size": size})
        for tenure, size in product((5, 10, 20), (8, 16))
    ]
    measured = [[] for _ in configurations]
    schedule = list(product(range(len(configurations)), seeds))
    Random(args.seed).shuffle(schedule)
    for index, seed in schedule:
        method, parameters = configurations[index]
        measured[index].append(search(data, method, seed, iterations=ITERATIONS,
                                      comparison_budget=COMPARISON_BUDGET, **parameters))
        if len(measured[index]) == len(seeds):
            print(method, parameters, flush=True)
    for (method, parameters), runs in zip(configurations, measured, strict=True):
        runs.sort(key=lambda run: run["algorithm_seed"])
        groups.append({"method": method, "parameters": parameters, "runs": runs})
        print(method, parameters, round(mean(run["objective"] for run in runs), 4), flush=True)

    best_known = max(run["objective"] for group in groups for run in group["runs"])
    for group in groups:
        group["summary"] = summarize(group["runs"], best_known)
    selected = [
        max((g for g in groups if g["method"] == method), key=lambda g: g["summary"]["mean_f"])
        for method in ("tabu", "annealing")
    ]
    experiment = {
        "data": str(args.data),
        "data_sha256": hashlib.sha256(content).hexdigest(),
        "seeds": list(seeds),
        "iterations": ITERATIONS,
        "comparison_budget": COMPARISON_BUDGET,
        "best_observed_f": best_known,
        "configurations": groups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(experiment, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    plot_convergence(selected, groups[0]["summary"]["mean_f"], data["quota_area"], args.output.with_suffix(".png"))


def benchmark_tabu_timing(data, digest, seed, output, *, resume=False):
    schedule = list(product((5, 10, 20), (8, 16), range(seed, seed + 3)))
    Random(seed).shuffle(schedule)
    result = {"data_sha256": digest, "iterations": ITERATIONS, "schedule": schedule, "runs": []}
    if resume:
        previous = json.loads(output.read_bytes())
        assert previous["data_sha256"] == digest and previous["schedule"] == [list(row) for row in schedule]
        result["runs"] = previous["runs"]
        if len(result["runs"]) == len(schedule):
            print(f"Хронометраж уже завершён: {len(schedule)}/{len(schedule)}. {output}", flush=True)
            return
    output.parent.mkdir(parents=True, exist_ok=True)
    for tenure, size, run_seed in schedule[len(result["runs"]):]:
        run = search(data, "tabu", run_seed, tenure=tenure, sample_size=size)
        result["runs"].append({key: run[key] for key in ("objective", "elapsed_seconds", "objective_evaluations")})
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tmp.replace(output)
        print(f"Хронометраж tabu: {len(result['runs'])}/{len(schedule)}", flush=True)


if __name__ == "__main__":
    main()
