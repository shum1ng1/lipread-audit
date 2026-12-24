import unittest

from validation.paired import HERE, load_clips, summarize
from validation.score import load_counts


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.clips = load_clips(HERE / "clips.csv")
        self.expected = load_counts(HERE / "counts.csv")

    def test_changes_by_source(self):
        results = summarize(self.clips, self.expected)
        for source, counts, changes in [
            ("A", (28, 530, 444, 436), (9, 15, 4)),
            ("B", (24, 669, 607, 587), (10, 12, 2)),
            ("all", (52, 1199, 1051, 1023), (19, 27, 6)),
        ]:
            totals = results[source].totals
            base, joint = totals["base"], totals["joint"]
            self.assertEqual((base.clips, base.n, base.char_edits, joint.char_edits), counts)
            self.assertEqual(results[source][1:], changes)
            self.assertEqual(sum(changes), base.clips)

    def test_missing_clip(self):
        self.clips.pop(("A", 1))
        with self.assertRaisesRegex(ValueError, "test_A"):
            summarize(self.clips, self.expected)

    def test_pinyin_counts_checked_even_when_cer_unchanged(self):
        clip = self.clips["B", 1]
        clip["front"] = clip["front"]._replace(pinyin_edits=clip["front"].pinyin_edits + 1)
        with self.assertRaisesRegex(ValueError, "test_B and front"):
            summarize(self.clips, self.expected)


if __name__ == "__main__":
    unittest.main()
