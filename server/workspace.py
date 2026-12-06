import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "protocol" / "workspace.json").read_text(encoding="utf-8"))


def to_sim(u, v, h=0.0):
    return tuple(
        origin + sum(coefficient * point for coefficient, point in zip(row, (u, v, h)))
        for origin, row in zip(CONFIG["sim_origin_m"], CONFIG["sim_basis"])
    )


def from_sim(position):
    relative = [point - origin for point, origin in zip(position, CONFIG["sim_origin_m"])]
    return tuple(sum(coefficient * point for coefficient, point in zip(column, relative))
                 for column in zip(*CONFIG["sim_basis"]))


def contains(u, v):
    bounds = CONFIG["v1_target_bounds_m"]
    return all(lower <= coordinate <= upper
               for coordinate, (lower, upper) in zip((u, v), bounds))
