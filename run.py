"""Единая точка входа для лабораторных работ."""

import argparse
import importlib
import json
from pathlib import Path
import sys

import yaml

from make_data import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", required=True, type=int, choices=range(1, 7))
    parser.add_argument("--seed", type=int, default=42, help="Первый сид алгоритма в серии")
    parser.add_argument("--config", type=Path, default=Path("configs/var6.yaml"))
    args = parser.parse_args()
    name = args.config.stem
    data_path = Path("data") / f"{name}.json"
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not data_path.exists() or generate(config, config["seed"]) != json.loads(data_path.read_bytes()):
        parser.error("Конфигурация должна соответствовать сохранённому набору данных.")
    if args.lab in (1, 5, 6) and name != "var6":
        parser.error("Эта серия использует сохранённый вариант 6.")
    module = importlib.import_module(f"experiment_lab{args.lab}")
    if args.lab in (1, 6):
        module.main(seed=args.seed)
    elif args.lab == 5:
        for lab in (2, 3):
            previous = json.loads(Path(f"results/lab{lab}-var6.json").read_bytes())
            if previous["seeds"] != list(range(args.seed, args.seed + 10)):
                parser.error("Для лабораторной № 5 сначала выполните серии № 2 и № 3 с тем же сидом.")
        module.main()
    else:
        sys.argv[1:] = ["--data", str(data_path), "--seed", str(args.seed)]
        if args.lab in (2, 3):
            sys.argv.extend(("--output", f"results/lab{args.lab}-{name}.json"))
        module.main()


if __name__ == "__main__":
    main()
