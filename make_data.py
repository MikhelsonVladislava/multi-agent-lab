"""Генерация исходных данных задачи о квартирах."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

import yaml


ROOMS = (3, 2, 1, 2, 3)
PLAIN_AREAS = (99, 61, 41, 61, 99)
ELITE_AREAS = (110, 72, 47, 72, 110)
STATUSES = ("доктор", "кандидат", "директор", "остальные")
STATUS_WEIGHTS = dict(zip(STATUSES, (1.0, 0.8, 0.9, 0.5)))


def build_fund(config):
    flats = []
    first_elite = config["plain_buildings"] + 1
    for building in range(1, config["buildings"] + 1):
        elite = building >= first_elite
        areas = ELITE_AREAS if elite else PLAIN_AREAS
        if config["corner_upgrade"] and building == first_elite:
            areas = (140, *areas[1:])
        for floor in range(2, config["floors"] + 1):
            for column, (rooms, area) in enumerate(zip(ROOMS, areas)):
                flats.append({
                    "id": len(flats),
                    "building": building,
                    "floor": floor,
                    "column": column,
                    "rooms": rooms,
                    "area": area,
                })
    return flats


def build_institutions(config, quota_area, flat_count, fund_area, seed):
    institution_count = config["institutions"]
    rates = config.get("rates")
    if rates is None:
        rng = Random(seed)
        rates = {
            f"Институт {number}": rng.randint(70, 300)
            for number in range(1, institution_count + 1)
        }
    if len(rates) != institution_count:
        raise ValueError("Число институтов в YAML не совпадает с числом ставок")
    if config["method"] != "proportional":
        raise ValueError("Генератор поддерживает пропорциональные квоты")

    total_rates = sum(rates.values())
    denominator = total_rates * fund_area
    institutions = []
    for name, rate in rates.items():
        area_numerator = quota_area * rate
        # Округление q / средней площади квартиры вверх в целых числах.
        commission = -(-area_numerator * flat_count // denominator)
        institutions.append({
            "name": name,
            "rate": rate,
            "quota_area": area_numerator / total_rates,
            "commission_flats": commission,
        })
    return institutions


def build_owners(config, fund, institutions, rng):
    buildings = list(range(1, fund["buildings"] + 1))
    room_weights = {1: 4, 2: 4, 3: 2}
    rooms = list(range(config["min_rooms"], config["max_rooms"] + 1))
    institution_names = [institution["name"] for institution in institutions]
    rates = [institution["rate"] for institution in institutions]
    top_floor = fund["floors"]

    owners = []
    for owner_id in range(config["count"]):
        institution = rng.choices(institution_names, weights=rates)[0]
        status = rng.choices(STATUSES, weights=config["status_mix"])[0]
        preferred_rooms = rng.choices(rooms, weights=[room_weights[n] for n in rooms])[0]
        preferred_buildings = buildings
        if rng.random() < 0.6:
            preferred_buildings = sorted(rng.sample(buildings, min(3, len(buildings))))

        floor_range = [2, top_floor]
        if top_floor >= 3 and rng.random() < 0.4:
            length = rng.randint(2, min(5, top_floor - 1))
            first_floor = rng.randint(2, top_floor - length + 1)
            floor_range = [first_floor, first_floor + length - 1]

        owners.append({
            "id": owner_id,
            "institution": institution,
            "status": status,
            "weight": STATUS_WEIGHTS[status],
            "rooms": preferred_rooms,
            "floor_range": floor_range,
            "buildings": preferred_buildings,
        })
    return owners


def generate(config, seed):
    fund = config["fund"]
    flats = build_fund(fund)
    fund_area = sum(flat["area"] for flat in flats)
    quota_area = fund["total_area"]
    institutions = build_institutions(config["quotas"], quota_area, len(flats), fund_area, seed)
    return {
        "seed": seed,
        "fund_area": fund_area,
        "quota_area": quota_area,
        "flats": flats,
        "institutions": institutions,
        "owners": build_owners(config["owners"], fund, institutions, Random(seed)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/example.yaml"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, default=Path("data/example.json"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = config["seed"] if args.seed is None else args.seed
    data = generate(config, seed)

    content = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    commission = sum(item["commission_flats"] for item in data["institutions"])
    print(f"Квартир: {len(data['flats'])}, владельцев: {len(data['owners'])}")
    print(f"Площадь фонда: {data['fund_area']} м², сумма квот: {data['quota_area']} м²")
    print(f"Сумма комиссий: {commission} квартир")
    print(f"{hashlib.sha256(content).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
