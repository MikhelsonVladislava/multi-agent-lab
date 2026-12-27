"""Эксперимент с UCB и одиночными методами на варианте 6."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib.pyplot as plt

from hyperheuristic import BUDGET, METHODS, run_hyperheuristic


LABELS = {
    "greedy": "Жадный", "tabu": "Tabu", "annealing": "Отжиг",
    "genetic": "ГА", "descent": "Спуск", "ucb": "UCB",
}


def summarize(runs):
    values = [r["objective"] for r in runs]
    summary = {f"mean_{key}": mean(r[key] for r in runs) for key in (
        "assigned", "quota_deviation", "quota_penalty", "elapsed_seconds", "objective_evaluations",
    )}
    return {
        **summary, "mean_f": mean(values), "median_f": median(values), "std_f": stdev(values),
        "best_f": max(values), "violations": sum(r["violations"] for r in runs),
    }


def plot(hybrid, opponent, output):
    figure, (quality, selection) = plt.subplots(2, 1, figsize=(8, 4.7), sharex=True, layout="constrained",
                                                 gridspec_kw={"height_ratios": [2, 1]})
    quality.step([1, *(b["total_evaluations"] for b in hybrid["batches"])],
                 [hybrid["initial_f"], *(b["best_f"] for b in hybrid["batches"])],
                 where="post", label="UCB")
    quality.axhline(opponent["objective"], color="0.35", linestyle="--",
                    label=f"Итог одиночного метода «{LABELS[opponent['method']]}»")
    quality.set_ylabel("Лучшее найденное f")
    quality.legend()
    quality.grid(alpha=0.2)
    for index, method in enumerate(METHODS):
        blocks = [(b["total_evaluations"] - b["evaluations"], b["evaluations"])
                  for b in hybrid["batches"] if b["method"] == method and b["evaluations"]]
        selection.broken_barh(blocks, (index - .35, .7), facecolors=f"C{index}")
    selection.set(yticks=range(len(METHODS)), yticklabels=[LABELS[m] for m in METHODS],
                  xlabel="Использовано оценок f, шт.", xlim=(0, BUDGET))
    figure.suptitle(f"Вариант 6, seed = {hybrid['seed']}")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main(seed=42):
    source = Path("data/var6.json")
    raw = source.read_bytes()
    data = json.loads(raw)
    groups = []
    output = Path("results")
    journal = output / "lab6-var6.jsonl"
    with journal.open("w", encoding="utf-8") as log:
        for method in ("ucb", *METHODS):
            runs = [run_hyperheuristic(data, run_seed, method) for run_seed in range(seed, seed + 10)]
            for run in runs:
                log.write(json.dumps({"scenario": "main", **run}, ensure_ascii=False, separators=(",", ":")) + "\n")
            summary = summarize(runs)
            groups.append({"method": method, "runs": runs, "summary": summary})
            print(method, summary["mean_f"], flush=True)
        reference = groups[0]["runs"][0]
        initial = dict(reference["assignments"])
        flat_by_id = {flat["id"]: flat for flat in data["flats"]}
        owner = max(initial, key=lambda owner_id: (flat_by_id[initial[owner_id]]["area"], owner_id))
        removed = initial.pop(owner)
        reduced = {**data, "flats": [f for f in data["flats"] if f["id"] != removed],
                   "fund_area": data["fund_area"] - flat_by_id[removed]["area"]}
        event = run_hyperheuristic(reduced, reference["seed"], initial=initial)
        scenario = {"removed_flat": removed, "affected_owner": owner, "before_event_f": reference["objective"],
                    "remaining_assignments": len(initial), "result": event}
        log.write(json.dumps({"scenario": "flat_removed", **scenario}, ensure_ascii=False, separators=(",", ":")) + "\n")

    winner = max(groups[1:], key=lambda group: group["summary"]["mean_f"])
    allocation = {method: {
        "evaluations": mean(sum(b["evaluations"] for b in r["batches"] if b["method"] == method) for r in groups[0]["runs"]),
        "steps": mean(sum(b["steps"] for b in r["batches"] if b["method"] == method) for r in groups[0]["runs"]),
        "gain": mean(sum(b["gain"] for b in r["batches"] if b["method"] == method) for r in groups[0]["runs"]),
    } for method in METHODS}
    (output / "lab6-var6.json").write_text(json.dumps({
        "data": str(source), "data_sha256": hashlib.sha256(raw).hexdigest(),
        "budget": BUDGET, "groups": groups, "allocation": allocation, "event": scenario,
    }, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    plot(reference, winner["runs"][0], output / "lab6-var6.png")


if __name__ == "__main__":
    main()
