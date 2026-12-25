"""Сверка результатов без обращения к GPU, Google Диску и моделям."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check(run):
    name = run["Запуск"]
    config = ROOT / "configs" / name
    meta = json.loads((config / "run_summary.json").read_text(encoding="utf-8"))
    ppo = json.loads((config / "config.json").read_text(encoding="utf-8"))
    assert meta["args"]["exp_name"] == name
    assert ppo["save_interval"] == meta["args"]["save_interval"]
    assert isclose(meta["elapsed_seconds"] / 60, float(run["Минуты"]), abs_tol=0.05)
    data = rows(RESULTS / f"{name}.csv")
    assert [int(x["episode"]) for x in data] == list(range(1, 11))
    distances = [float(x["distance_m"]) for x in data]
    successes = [d < 0.05 for d in distances]
    assert [x["success"] for x in data] == list(map(str, successes))
    assert sum(successes) * 10 == int(run["SR, %"])
    reward = mean(float(x["reward"]) for x in data)
    assert isclose(reward, float(run["Награда теста"]), abs_tol=0.005)
    assert isclose(mean(distances) * 100, float(run["До цели, см"]), abs_tol=0.005)
    assert (ROOT / "graphs" / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    print(f"{name:20s} {sum(successes):2}/10  {reward:8.2f}  {mean(distances)*100:5.2f} см")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Запустите проверку без флага -O.")
    runs = rows(RESULTS / "panda_results.csv")
    assert len(runs) == len({x["Запуск"] for x in runs}) == 5
    for run in runs:
        check(run)
