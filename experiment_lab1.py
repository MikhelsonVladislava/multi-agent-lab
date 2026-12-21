"""Сравнение способов распределения на зафиксированных данных варианта 6."""

import hashlib
import json
import platform
from pathlib import Path
from statistics import mean

import yaml

from auction import METHODS, run_auction


LABELS = {
    "sealed_first_price": "Закрытая первая цена", "english": "Английский",
    "vickrey": "Викри", "dutch": "Голландский", "greedy": "Жадный",
}


def plot_convergence(data, runs, output):
    import matplotlib.pyplot as plt

    weights = {owner["id"]: owner["weight"] for owner in data["owners"]}
    areas = {flat["id"]: flat["area"] for flat in data["flats"]}
    figure, axis = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    for method in METHODS:
        histories = []
        for run in (r for r in runs if r["method"] == method):
            values = [-run["quota_weight"] * data["quota_area"]]
            for row in run["rounds"]:
                values.append(values[-1] + weights[row["owner_id"]] + run["quota_weight"] * areas[row["flat_id"]])
            histories.append(values)
        steps = range(max(map(len, histories)))
        averages = [mean(values[i] for values in histories if i < len(values)) for i in steps]
        line, = axis.plot(steps, averages, label=LABELS[method],
                          linestyle="--" if method == "dutch" else "-")
        for values in histories:
            axis.plot(values, color=line.get_color(), alpha=0.12, linewidth=0.6)
    axis.set(xlabel="Число назначений", ylabel="Оценка f")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main(seed=42):
    source = Path("data/var6.json")
    content = source.read_bytes()
    data = json.loads(content)
    runs = [
        run_auction(data, method=method, seed=run_seed)
        for run_seed in range(seed, seed + 10)
        for method in METHODS
    ]
    experiment = {
        "data": str(source),
        "data_sha256": hashlib.sha256(content).hexdigest(),
        "python": platform.python_version(),
        "pyyaml": yaml.__version__,
        "runs": runs,
    }
    output = Path("results/lab1-var6.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(experiment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_convergence(data, runs, output.with_suffix(".png"))
    print(f"Прогонов: {len(runs)}. Результаты: {output}")


if __name__ == "__main__":
    main()
