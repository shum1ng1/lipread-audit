"""Compute micro-averaged error rates from anonymized edit counts."""

import csv
from pathlib import Path
from typing import NamedTuple


class Counts(NamedTuple):
    clips: int
    n: int
    substitutions: int
    deletions: int
    insertions: int
    pinyin_edits: int

    @property
    def char_edits(self):
        return self.substitutions + self.deletions + self.insertions

    @property
    def cer(self):
        return self.char_edits / self.n

    @property
    def pinyin_error_rate(self):
        return self.pinyin_edits / self.n


METHODS = ("base", "front", "joint")
GROUPS = ("test_A", "test_B", "audited", "within", "dev")
COLUMNS = ("clips", "reference_symbols", "substitutions", "deletions",
           "insertions", "pinyin_edits")


def load_counts(path):
    """Check totals and pool only the two disjoint test sources."""
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["group"], row["method"]
            if key in rows:
                raise ValueError(f"Duplicate row {key}")
            values = Counts(*(int(row[k]) for k in COLUMNS))
            if (min(values) < 0 or values.clips < 1 or values.n < 1
                    or values.substitutions + values.deletions > values.n):
                raise ValueError(f"Invalid counts {key}")
            rows[key] = values
    if set(rows) != {(g, m) for g in GROUPS for m in METHODS}:
        raise ValueError("Expected each method on each source exactly once")
    for group in GROUPS:
        if len({rows[group, m][:2] for m in METHODS}) != 1:
            raise ValueError(f"Different reference sizes for {group}")
    for method in METHODS:
        pair = rows["test_A", method], rows["test_B", method]
        rows["test", method] = Counts(*map(sum, zip(*pair)))
    return rows


def main():
    rows = load_counts(Path(__file__).with_name("counts.csv"))
    print(f"{'Group':<9} {'Method':<7} {'Clips':>5} {'N':>5} "
          f"{'Edits':>6} {'CER':>8} {'Py edits':>9} {'Py error':>9}")
    for group in ("test", *GROUPS):
        for method in METHODS:
            v = rows[group, method]
            print(f"{group:<9} {method:<7} {v.clips:5d} {v.n:5d} "
                  f"{v.char_edits:6d} {v.cer:8.2%} {v.pinyin_edits:9d} "
                  f"{v.pinyin_error_rate:9.2%}")
    base, joint = rows["test", "base"], rows["test", "joint"]
    print(f"Test CER change (joint - base): {(joint.cer-base.cer)*100:+.2f} pp")


if __name__ == "__main__":
    main()
