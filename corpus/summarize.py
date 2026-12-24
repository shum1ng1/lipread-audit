"""Recompute totals using only the anonymized tables next to this file."""
import csv
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def total(rows, column):
    return sum((Decimal(r[column]) for r in rows), Decimal(0))


def show(label, rows):
    values = [total(rows, col) for col in ("clips", "seconds", "chars", "frames",
                                           "sampled", "audited")]
    print(f"{label:<12}", *(f"{n:>9}" for n in values))


def main():
    screening = read("screen.csv")
    sources = read("sources.csv")
    external = [r for r in sources if r["source"] != "local"]
    if len({r["source"] for r in external}) != len(external):
        raise ValueError("An external source occurs more than once")
    for stage in screening:
        count = sum(r["split"] == stage["stage"] for r in external)
        if count != int(stage["external_files"]):
            raise ValueError(f"Source count mismatch for {stage['stage']}")
    for name, stages in [("Candidates", screening),
                         ("Included", [r for r in screening if not r["stage"].endswith("_drop")])]:
        print(name, total(stages, "external_files"), "external files,",
              total(stages, "listed_seconds"), "listed seconds")
    print("Initial split including local recording:", total(sources, "initial_clips"),
          "clips,", total(sources, "initial_seconds"), "seconds")
    print("Subset           Clips   Seconds     Chars    Frames   Sampled   Audited")
    for part in ("train", "dev", "test", "within"):
        show(part, [r for r in sources if r["split"] == part])
    show("all", sources)
    show("external", external)
    show("local", [r for r in sources if r["source"] == "local"])
    print("Rates count reference characters per second, including short pauses.")
    train = [r for r in sources if r["split"] == "train"]
    print("Pooled train rate", round(total(train, "chars") / total(train, "seconds"), 3))
    for row in read("grams.csv"):
        print(row["length"], "character windows:", row["windows"],
              "total,", row["distinct"], "distinct,", row["repeated_types"], "repeated")


if __name__ == "__main__":
    main()
