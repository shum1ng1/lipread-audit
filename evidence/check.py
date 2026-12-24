"""Recalculate derived quantities from the released aggregate tables."""
import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def rows(stem):
    with (ROOT / f"{stem}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def best_run(stem):
    # Same development objective and tie-breaks as in adapter/train.py.
    table = rows(stem)
    winners = []
    for epoch in range(1, 10):
        group = [r for r in table if int(r["epoch"]) == epoch]
        if len(group) != 12:
            raise ValueError(f"Missing settings for {stem} epoch {epoch}")

        def criterion(r):
            a, b = int(r["dev_ed"]), int(r["dev_per_ed"])
            return (a + b, a, b, int(r["dev_n"]), int(r["dev_output_len"]),
                    float(r["scale"]), float(r["blank_shift"]))

        winners.append(min(group, key=criterion))
    return min(winners, key=lambda r: int(r["dev_ed"]) + int(r["dev_per_ed"]))


def main():
    for stem in ("front_history", "joint_history"):
        row = best_run(stem)
        print(stem, "epoch", row["epoch"], "scale", row["scale"],
              "blank", row["blank_shift"], "dev errors", row["dev_ed"], row["dev_per_ed"])
    for row in rows("ablation"):
        print("CER", row["variant"], f"{int(row['char_edits'])/int(row['reference']):.2%}")

    rates = defaultdict(list)
    for row in rows("speech_rate"):
        rates[row["condition"]].append(row)
    for condition, group in rates.items():
        total = sum(int(v["syllables"]) for v in group)
        seconds = sum(Decimal(v["duration_s"]) for v in group)
        print(condition, len(group), total, seconds, f"{total/seconds:.2f} syllables/s")

    fastest_match = max(rows("speed"), key=lambda v: float(v["mean_similarity"]))
    print("Best match", fastest_match["playback"], "duration", fastest_match["duration_s"])
    for key in ("unique_frames", "gap_valid", "after_mask"):
        print(key, sum(int(v[key]) for v in rows("windows")))
    for v in rows("dtw_summary"):
        if v["split"] == "test":
            print("DTW", v["n"], "syllables", v["count"], "queries",
                  "exact@1", v["exact_1"], "exact@5", v["exact_5"])

    group_scores = defaultdict(list)
    for row in rows("word_scores"):
        group_scores[int(row["group"])].append(row)
    print("Group    n    chou      kan      fen    fen>chou")
    for key, group in sorted(group_scores.items()):
        scores = [median(float(v[k]) for v in group) for k in ("chou", "kan", "fen")]
        number = sum(float(v["fen"]) > float(v["chou"]) for v in group)
        print(f"{key:5d} {len(group):4d}", *(f"{v:8.2f}" for v in scores), f"{number:7d}")


if __name__ == "__main__":
    main()
