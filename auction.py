"""Аукционы и жадное назначение для подготовленного фонда квартир."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from time import perf_counter


METHODS = ("sealed_first_price", "english", "vickrey", "dutch", "greedy")
CLOCK_STEPS = 100


def matches(owner, flat):
    first_floor, last_floor = owner["floor_range"]
    return (
        owner["rooms"] == flat["rooms"]
        and flat["building"] in owner["buildings"]
        and first_floor <= flat["floor"] <= last_floor
    )


def evaluate_assignments(data, pairs, quota_weight=0.001):
    """Проверить итоговое распределение по общим правилам квартирной задачи."""
    owners = {item["id"]: item for item in data["owners"]}
    flats = {item["id"]: item for item in data["flats"]}
    institutions = {item["name"]: item for item in data["institutions"]}
    spent = dict.fromkeys(institutions, 0)
    assigned = dict.fromkeys(institutions, 0)
    owner_ids, flat_ids = set(), set()
    violations = 0
    priority = 0
    for owner_id, flat_id in pairs:
        owner, flat = owners[owner_id], flats[flat_id]
        name = owner["institution"]
        violations += int(not matches(owner, flat)) + (owner_id in owner_ids) + (flat_id in flat_ids)
        owner_ids.add(owner_id)
        flat_ids.add(flat_id)
        spent[name] += flat["area"]
        assigned[name] += 1
        priority += owner["weight"]
    violations += sum(
        spent[name] > item["quota_area"] or assigned[name] > item["commission_flats"]
        for name, item in institutions.items()
    )
    deviation = sum(abs(item["quota_area"] - spent[name]) for name, item in institutions.items())
    return {
        "assigned": len(owner_ids),
        "unassigned": len(owners) - len(owner_ids),
        "priority": priority,
        "quota_deviation": deviation,
        "quota_penalty": quota_weight * deviation,
        "violations": violations,
        "objective": priority - quota_weight * deviation - violations,
    }


def trade_lot(bids, method, owner_order=None):
    """Вернуть ID победителя и цену в единицах ставки."""
    tie_order = (lambda owner_id: owner_id) if owner_order is None else owner_order.__getitem__
    ranked = sorted(bids, key=lambda owner_id: (-bids[owner_id], tie_order(owner_id)))
    if method == "vickrey":
        price = bids[ranked[1]] if len(ranked) > 1 else 0.0
        return ranked[0], price

    if method == "dutch":
        for tick in range(CLOCK_STEPS, -1, -1):
            price = tick / CLOCK_STEPS
            accepting = [owner_id for owner_id in bids if bids[owner_id] >= price]
            if accepting:
                return min(accepting, key=tie_order), price

    # Открытые торги с возрастающей ценой: участник выходит, когда цена
    # превышает его оценку. При одновременном выходе действует порядок ID.
    active = ranked
    for tick in range(1, CLOCK_STEPS + 1):
        if len(active) == 1:
            return active[0], (tick - 1) / CLOCK_STEPS
        price = tick / CLOCK_STEPS
        remaining = [owner_id for owner_id in active if bids[owner_id] >= price]
        if not remaining:
            return min(active, key=tie_order), (tick - 1) / CLOCK_STEPS
        active = remaining
    return min(active, key=tie_order), 1.0


def run_auction(data, quota_weight=0.001, method="sealed_first_price", seed=None, initial_assignment=None):
    if method not in METHODS:
        raise ValueError(f"Неизвестный тип аукциона: {method}")
    start = perf_counter()
    flats = {flat["id"]: flat for flat in data["flats"]}
    owners = {owner["id"]: owner for owner in data["owners"]}
    owner_ids = sorted(owners)
    flat_ids = sorted(flats)
    if seed is not None:
        rng = Random(seed)
        rng.shuffle(owner_ids)
        rng.shuffle(flat_ids)
    owner_order = {owner_id: rank for rank, owner_id in enumerate(owner_ids)}
    flat_order = {flat_id: rank for rank, flat_id in enumerate(flat_ids)}
    institutions = {item["name"]: item for item in data["institutions"]}
    candidates = {
        owner_id: [flat for flat in flats.values() if matches(owner, flat)]
        for owner_id, owner in owners.items()
    }
    available = set(flats)
    waiting = dict(owners)
    spent = dict.fromkeys(institutions, 0)
    assigned = dict.fromkeys(institutions, 0)
    rounds = []
    bid_evaluations = valuation_evaluations = eligible_pairs = winning_lot_bids = 0
    greedy = method == "greedy"
    if greedy:
        for owner_id, flat_id in (initial_assignment or {}).items():
            name = waiting.pop(owner_id)["institution"]
            available.remove(flat_id)
            spent[name] += flats[flat_id]["area"]
            assigned[name] += 1
            rounds.append({"round": len(rounds) + 1, "owner_id": owner_id, "flat_id": flat_id,
                           "institution": name, "bid": None, "bidders": 0, "price": None})
        # Очередь строится один раз по весу и числу подходящих квартир
        # в исходном фонде. Доступность проверяется в момент назначения.
        queue = iter(sorted(
            waiting, key=lambda owner_id: (
                -owners[owner_id]["weight"], len(candidates[owner_id]), owner_order[owner_id]
            )
        ))

    while available and waiting:
        participants = waiting.items()
        if greedy:
            next_owner = next(queue, None)
            if next_owner is None:
                break
            participants = ((next_owner, owners[next_owner]),)

        bids = []
        lot_bids = defaultdict(dict)
        for owner_id, owner in participants:
            name = owner["institution"]
            institution = institutions[name]
            quota = institution["quota_area"]
            remaining = quota - spent[name]
            if remaining <= 0 or assigned[name] >= institution["commission_flats"]:
                continue
            eligible = [
                flat for flat in candidates[owner_id]
                if flat["id"] in available and flat["area"] <= remaining
            ]
            if not eligible:
                continue
            if greedy:
                flat = min(eligible, key=lambda flat: (flat["area"], flat_order[flat["id"]]))
                bids.append((None, flat["area"], owner_id, flat["id"]))
                continue
            # Вес заявки умножается на неиспользованную долю квоты.
            value = owner["weight"] * remaining / quota
            valuation_evaluations += 1
            eligible_pairs += len(eligible)
            if method == "sealed_first_price":
                flat = max(eligible, key=lambda flat: (flat["area"], -flat_order[flat["id"]]))
                bids.append((value, flat["area"], owner_id, flat["id"]))
            else:
                for flat in eligible:
                    lot_bids[flat["id"]][owner_id] = value

        if greedy:
            if not bids:
                continue
            winning_bid, area, owner_id, flat_id = bids[0]
            bidder_count = 0
            price = None
        elif method == "sealed_first_price":
            if not bids:
                break
            winning_bid, area, owner_id, flat_id = max(
                bids, key=lambda bid: (bid[0], bid[1], -owner_order[bid[2]], -flat_order[bid[3]])
            )
            bidder_count = len(bids)
            winning_lot_bids += sum(bid[3] == flat_id for bid in bids)
            price = winning_bid
        else:
            if not lot_bids:
                break
            flat_id = max(
                lot_bids, key=lambda flat_id: (len(lot_bids[flat_id]), flats[flat_id]["area"], -flat_order[flat_id])
            )
            submitted = lot_bids[flat_id]
            owner_id, price = trade_lot(submitted, method, owner_order)
            winning_bid = submitted[owner_id]
            area = flats[flat_id]["area"]
            bidder_count = len(submitted)
            winning_lot_bids += bidder_count

        bid_evaluations += bidder_count
        owner = waiting.pop(owner_id)
        name = owner["institution"]
        available.remove(flat_id)
        spent[name] += area
        assigned[name] += 1
        rounds.append({
            "round": len(rounds) + 1,
            "owner_id": owner_id,
            "flat_id": flat_id,
            "institution": name,
            "bid": winning_bid,
            "bidders": bidder_count,
            "price": price,
        })
    elapsed = perf_counter() - start

    metrics = evaluate_assignments(data, [(row["owner_id"], row["flat_id"]) for row in rounds], quota_weight)
    if not available:
        stop_reason = "fund_exhausted"
    elif not waiting:
        stop_reason = "all_owners_assigned"
    else:
        stop_reason = "no_eligible_bids"
    return {
        "seed": data["seed"],
        "algorithm_seed": seed,
        "method": method,
        "quota_weight": quota_weight,
        "rounds": rounds,
        "stop_reason": stop_reason,
        **metrics,
        "bid_evaluations": bid_evaluations,
        "valuation_evaluations": valuation_evaluations,
        "eligible_pairs": eligible_pairs,
        "winning_lot_bids": winning_lot_bids,
        "objective_evaluations": 1,
        "elapsed_seconds": elapsed,
        "institutions": [
            {
                "name": name,
                "quota_area": item["quota_area"],
                "spent_area": spent[name],
                "assigned": assigned[name],
                "commission_flats": item["commission_flats"],
            }
            for name, item in institutions.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/example.json"))
    parser.add_argument("--method", choices=METHODS, default="sealed_first_price")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quota-weight", type=float, default=0.001)
    parser.add_argument("--seed", type=int, help="Сид разрешения ничьих")
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    result = run_auction(data, args.quota_weight, args.method, args.seed)
    if args.method == "greedy":
        output_name = f"greedy-{args.data.stem}.json"
    else:
        suffix = "" if args.method == "sealed_first_price" else f"-{args.method}"
        output_name = f"auction-{args.data.stem}{suffix}.json"
    output = args.output or Path("results") / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Выдано квартир: {result['assigned']} из {len(data['owners'])}")
    print(f"Отклонение от квот: {result['quota_deviation']:.2f} м²")
    print(f"Нарушений: {result['violations']}, f: {result['objective']:.3f}")
    if args.method != "greedy":
        print(f"Раундов: {len(result['rounds'])}")
        print(f"Вычислений ценности: {result['valuation_evaluations']}, допустимых пар: {result['eligible_pairs']}, "
              f"ставок на выбранную квартиру: {result['winning_lot_bids']}")
    print(f"Время: {result['elapsed_seconds']:.4f} с. Журнал: {output}")


if __name__ == "__main__":
    main()
