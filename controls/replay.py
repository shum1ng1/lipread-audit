"""Score four fixed five-syllable candidates on the 66 s clip, including two controls."""
import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from reproduce import load

LABELS = "ABCD"
PAIRS = ((0, 1), (2, 0), (3, 1))


def comparisons(metadata, values):
    """Count strict wins and ties separately for each boundary setting."""
    if values.shape != (len(metadata), len(LABELS)) or not np.isfinite(values).all():
        raise ValueError("Expected four finite CTC scores per input")
    windows = {}
    for row, scores in zip(metadata, values):
        key = row["left_ms"], row["right_ms"]
        views = windows.setdefault(key, {})
        if row["view"] in views:
            raise ValueError(f"Repeated view at {key}")
        views[row["view"]] = scores
    shifts = (-25, 0, 25)
    if set(windows) != set(product(shifts, repeat=2)):
        raise ValueError("Expected nine boundary settings")
    counts = {}
    for key, views in sorted(windows.items()):
        if set(views) != set(map(str, range(1, 49))):
            raise ValueError(f"Incomplete view grid at {key}")
        scores = np.stack(list(views.values()))
        counts[key] = [(int(sum(scores[:, i] > scores[:, j])),
                        int(sum(scores[:, i] == scores[:, j]))) for i, j in PAIRS]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Export individual CTC log scores to a new file")
    args = parser.parse_args()
    config, metadata, values = load(HERE)
    for key, candidate in zip(LABELS, config["candidates"]):
        print(key, candidate["text"], candidate["pinyin"])
    print("\nBoundary shifts (ms)   Strict wins / 48 (ties in brackets)")
    print("   start    end" + "".join(f"{LABELS[i]}>{LABELS[j]}".rjust(13) for i, j in PAIRS))
    for (left, right), pairs in comparisons(metadata, values).items():
        print(f"{left:8d}{right:7d}" + "".join(f"{n} ({ties})".rjust(13) for n, ties in pairs))
    print("One clip, repeated settings. These counts do not measure transcription accuracy.")
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([*metadata[0], *LABELS])
            for row, scores in zip(metadata, values):
                writer.writerow([*row.values(), *scores])


if __name__ == "__main__":
    main()
