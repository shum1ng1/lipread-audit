"""Compare character edits on matched clips and verify all held-out totals."""

import csv
from pathlib import Path
from typing import NamedTuple

if __package__:
    from .score import COLUMNS, METHODS, Counts, load_counts
else:
    from score import COLUMNS, METHODS, Counts, load_counts


HERE = Path(__file__).resolve().parent
SOURCES = ("A", "B")
FIELDS = ("source", "clip", "reference_symbols",
          *(f"{m}_{field}" for m in METHODS for field in COLUMNS[2:]))


class Result(NamedTuple):
    totals: dict[str, Counts]
    fewer: int
    same: int
    more: int


def load_clips(path):
    """Read one matched observation per source and anonymous clip number."""
    clips = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected clip table schema")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row {reader.line_num}")
            key = row["source"], int(row["clip"])
            if key[0] not in SOURCES or key[1] < 1 or key in clips:
                raise ValueError(f"Invalid or duplicate clip {key}")
            n = int(row["reference_symbols"])
            clips[key] = {}
            for m in METHODS:
                v = Counts(1, n, *(int(row[f"{m}_{c}"]) for c in COLUMNS[2:]))
                if n < 1 or min(v) < 0 or v.substitutions + v.deletions > n:
                    raise ValueError(f"Invalid counts for {key} and {m}")
                clips[key][m] = v
    return clips


def summarize(clips, expected):
    """Pool by reference length for CER and count the signs of paired changes."""
    results = {}
    for source in (*SOURCES, "all"):
        rows = [v for (s, _), v in clips.items() if source in (s, "all")]
        if not rows:
            raise ValueError(f"No rows for {source}")
        group = "test" if source == "all" else f"test_{source}"
        totals = {}
        for m in METHODS:
            totals[m] = Counts(*map(sum, zip(*(r[m] for r in rows))))
            if totals[m] != expected[group, m]:
                raise ValueError(f"Counts disagree for {group} and {m}")
        changes = [r["joint"].char_edits - r["base"].char_edits for r in rows]
        results[source] = Result(totals, sum(d < 0 for d in changes),
                                 changes.count(0), sum(d > 0 for d in changes))
    return results


def main():
    results = summarize(load_clips(HERE / "clips.csv"), load_counts(HERE / "counts.csv"))
    print("Per-clip edit counts compared with base (joint - base)")
    print("Source  clips     N   base CER  front CER  joint CER   fewer   same   more")
    for source, (totals, fewer, same, more) in results.items():
        base = totals["base"]
        rates = " ".join(f"{totals[m].cer:10.2%}" for m in METHODS)
        print(f"{source:<6} {base.clips:6} {base.n:5} {rates} {fewer:7} {same:6} {more:6}")


if __name__ == "__main__":
    main()
