"""Pair identical sampling conditions with and without horizontal reflection."""
import argparse
import csv
from pathlib import Path

import numpy as np

from reproduce import load

KEYS = ("group", "scale", "speed", "model", "offset_ms")


def paired(meta, values):
    """Compare A minus B within each view, using the original scoring window."""
    pairs = {}
    for row, (a, b) in zip(meta, values):
        if row["left_ms"] or row["right_ms"]:
            continue
        key = tuple(row[k] for k in KEYS)
        direction = int(row["mirror"])
        entry = pairs.setdefault(key, {})
        if direction not in (0, 1) or direction in entry:
            raise ValueError(f"Invalid orientation for {key}")
        entry[direction] = float(a - b)
    if any(set(v) != {0, 1} for v in pairs.values()):
        raise ValueError("Missing orientation in a matched pair")
    return {k: (v[0], v[1]) for k, v in pairs.items()}


def summarize(pairs):
    x, y = np.array(list(pairs.values())).T
    if not np.isfinite([x, y]).all():
        raise ValueError("Non-finite margins")
    return {
        "pairs": len(pairs),
        "A_to_B": int(sum((x > 0) & (y < 0))),
        "B_to_A": int(sum((x < 0) & (y > 0))),
        "A_to_A": int(sum((x > 0) & (y > 0))),
        "B_to_B": int(sum((x < 0) & (y < 0))),
        "tie_in_either": int(sum((x == 0) | (y == 0))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Export per-pair margins to a new file")
    args = parser.parse_args()
    config, meta, values = load()
    candidates = config["candidates"]
    print("A", candidates[0]["text"], "    B", candidates[1]["text"])
    pairs = paired(meta, values)
    print("Original -> mirror, nominal interval only")
    for model in ("base", "adapt", "all"):
        subset = {k: v for k, v in pairs.items() if model in (k[3], "all")}
        print(model, summarize(subset))
    print("One clip, two supplied candidates. Counts are not accuracy estimates.")
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([*KEYS, "original_A_minus_B", "mirror_A_minus_B"])
            for key, margins in pairs.items():
                writer.writerow([*key, *margins])


if __name__ == "__main__":
    main()
