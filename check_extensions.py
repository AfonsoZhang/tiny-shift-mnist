"""Check the two published extensions without downloading images or importing NumPy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFSETS = {(y, x) for y in range(-4, 5) for x in range(-4, 5)}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def percent(n, total):
    return round(100 * n / total, 6)


def check(folder, joint, run):
    root = ROOT / folder
    reference = root / "results"
    tables = root / ("run" if run else "results")
    doc = json.loads((reference / "summary.json").read_text(encoding="utf8"))
    classes = rows(tables / "classes.csv")
    positions = rows(tables / "positions.csv")
    groups = ("all", "hanzi", "emnist") if joint else ("all",)
    count = 3817 if joint else 62
    assert len(doc["models"]) == 5
    assert len(classes) == 5 * count and len(positions) == 5 * 81 * len(groups)
    for name, model in doc["models"].items():
        suffix = ".py" if name[-1].isdigit() else ".bin"
        raw = (root / "models" / (name + suffix)).read_bytes()
        assert len(raw) == model["bytes"], name
        assert hashlib.sha256(raw).hexdigest() == model["sha256"], name
        key = "id" if joint else "index"
        subset = {int(r[key]): r for r in classes if r["model"] == name}
        assert set(subset) == set(range(count)), name
        focus = "hanzi" if joint else "letters"
        bounds = {"all": (0, count), "digits": (0, 10)}
        if joint:
            bounds.update(hanzi=(62, count), emnist=(0, 62), uppercase=(10, 36), lowercase=(36, 62))
        else:
            bounds.update(letters=(10, 62), upper=(10, 36), lower=(36, 62))
        for group, (lo, hi) in bounds.items():
            n = sum(int(subset[i]["n"]) for i in range(lo, hi))
            hits = sum(int(subset[i]["correct"]) for i in range(lo, hi))
            if group == "all":
                assert n == doc["test"]
            if not joint and group == "all":
                assert hits == model["clean_correct"]
                assert percent(hits, n) == model["clean_pct"]
            else:
                g = model["groups"][group]
                assert (n, hits) == (g["n"], g["correct"])
                assert percent(hits, n) == g["clean_pct" if joint else "accuracy_pct"]
        for group in groups:
            g = model["groups"][group] if joint else model
            grid = {(int(r["dy"]), int(r["dx"])): r for r in positions
                    if r["model"] == name and r.get("group", "all") == group}
            assert set(grid) == OFFSETS
            size = g["panel"] if joint else doc["test"]
            assert all(int(r["n"]) == size for r in grid.values())
            hits = [int(r["correct"]) for r in grid.values()]
            assert percent(sum(hits), 81 * size) == g["mean81_pct" if joint else "mean_81_pct"]
            assert percent(min(hits), size) == g["worst_pct"]
            assert int(grid[tuple(g["worst_dy_dx"])]["correct"]) == min(hits)
            assert percent(int(grid[0, 0]["correct"]), size) == g["panel_clean_pct" if joint else "clean_pct"]
            intact = sum(int(r["intact"]) for pos, r in grid.items() if pos != (0, 0))
            assert intact == (g["intact_pairs"] if joint else doc["intact_pairs"])
            flips = sum(int(r["changed_intact" if joint else "intact_flips"]) for r in grid.values())
            assert flips == g["intact_flips"] == 0
        print(folder, name, focus, model["groups"][focus]["correct"], "correct")
    print("PASS", folder, len(classes), "class rows,", len(positions), "position rows")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Compare both run/ directories with the published summaries.")
    args = parser.parse_args()
    check("EMNIST-ByClass", False, args.run)
    check("EMNIST-Hanzi", True, args.run)
