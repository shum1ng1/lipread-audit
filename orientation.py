"""Compare candidate margins in matched original and horizontally flipped views."""
import argparse
import csv
from pathlib import Path

import numpy as np

from controls.replay import HERE
from mirror import paired, summarize
from reproduce import load

CONTROL_KEYS = ("stretch", "crop", "encoder", "offset_ms")


def control_pairs(meta, scores):
    """Use C minus A. The grid contains 24 pairs, with two orientations per pair."""
    groups = {}
    for row, (a, _, c, _) in zip(meta, scores, strict=True):
        if row["left_ms"] or row["right_ms"]:
            continue
        key = tuple(row[field] for field in CONTROL_KEYS)
        direction = int(row["mirror"])
        group = groups.setdefault(key, {})
        if direction in group or direction not in (0, 1):
            raise ValueError(f"Duplicate or invalid direction at {key}")
        group[direction] = float(c - a)
    if len(groups) != 24 or any(set(pair) != {0, 1} for pair in groups.values()):
        raise ValueError("Expected 24 complete matched settings")
    return {k: (v[0], v[1]) for k, v in groups.items()}


def experiments():
    """Positive favors the first named candidate, negative favors the second."""
    config, meta, scores = load(HERE)
    controls = config["candidates"]
    yield "controls", controls[2]["text"], controls[0]["text"], control_pairs(meta, scores)
    config, meta, scores = load()
    first, second = [r["text"] for r in config["candidates"]]
    yield "mirror", first, second, paired(meta, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Export margins to a new file")
    args = parser.parse_args()
    output = []
    for name, first, second, pairs in experiments():
        result = summarize(pairs)
        x, y = np.asarray(list(pairs.values())).T
        print(f"{name}: {first} − {second}  (log score)")
        print("  matched pairs", len(x), "first to second", result["A_to_B"],
              "second to first", result["B_to_A"], "ties", result["tie_in_either"])
        print("  median margin, original / reflected", f"{np.median(x):+.3f}",
              f"{np.median(y):+.3f}")
        for key, (original, reflected) in pairs.items():
            output.append((name, "|".join(key), original, reflected))
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["experiment", "setting", "original", "reflected"])
            writer.writerows(output)


if __name__ == "__main__":
    main()
