"""Consistency across the corpus, adaptation, evaluation and case tables."""
import unittest
from decimal import Decimal
from pathlib import Path

from corpus.summarize import read, total
from evidence.check import best_run, rows
from validation.score import load_counts


class StudyTests(unittest.TestCase):
    def test_corpus(self):
        items = read("sources.csv")
        self.assertEqual(total(items, "clips"), 410)
        self.assertEqual(total(items, "seconds"), Decimal("1572.330"))
        self.assertEqual(total(items, "frames"), 39308)
        self.assertEqual(total(items, "chars"), 8969)
        fit = [x for x in items if x["split"] == "train"]
        self.assertEqual(total(fit, "clips"), 315)
        self.assertEqual(total(fit, "seconds"), Decimal("1173.364"))
        self.assertEqual(total(fit, "chars"), 6701)

    def test_test_set(self):
        totals = load_counts(Path(__file__).resolve().parents[1] / "validation" / "counts.csv")
        test = [r for r in read("sources.csv") if r["split"] == "test"]
        self.assertEqual(total(test, "clips"), totals["test", "joint"].clips)
        self.assertEqual(total(test, "chars"), totals["test", "joint"].n)
        for r in rows("ablation"):
            if r["variant"] in ("base", "joint"):
                v = totals["test", r["variant"]]
                self.assertEqual(v.char_edits, int(r["char_edits"]))
                self.assertEqual(v.pinyin_edits, int(r["pinyin_edits"]))

    def test_model_selection(self):
        for kind, epoch, blank in [("front", 9, 0), ("joint", 5, -1)]:
            best = best_run(kind + "_history")
            self.assertEqual((int(best["epoch"]), float(best["scale"]),
                              float(best["blank_shift"])), (epoch, .5, blank))

    def test_frames_and_word_test(self):
        windows = rows("windows")
        self.assertEqual([sum(int(r[c]) for r in windows)
                          for c in ("unique_frames", "gap_valid", "after_mask")],
                         [355, 305, 288])
        self.assertEqual(len(rows("lip_gap")), 29)
        self.assertEqual(len(rows("caption")), 8)
        trials = rows("word_scores")
        keys = {(r["group"], r["scale"], r["offset_ms"], r["mirror"], r["model"])
                for r in trials}
        self.assertEqual(len(keys), 192)
        self.assertEqual(len(trials), len(keys))
        self.assertTrue(all(float(r["fen"]) > float(r["chou"]) for r in trials))


if __name__ == "__main__":
    unittest.main()
