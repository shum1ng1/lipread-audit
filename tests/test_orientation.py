"""Paired counts for both panels of the orientation figure."""
import unittest

from controls.replay import HERE
from mirror import summarize
from orientation import control_pairs, experiments
from reproduce import load


class OrientationTests(unittest.TestCase):
    def test_figure_counts(self):
        cases = list(experiments())
        self.assertEqual([r[0] for r in cases], ["controls", "mirror"])
        self.assertEqual(cases[0][1:3], ("我家五斤半", "我吓唬你吗"))
        for case, counts in zip(cases, [(12, 1, 9, 2), (12, 51, 0, 3)], strict=True):
            summary = summarize(case[3])
            self.assertEqual(summary["tie_in_either"], 0)
            labels = ["A_to_A", "A_to_B", "B_to_A", "B_to_B"]
            self.assertEqual(tuple(summary[k] for k in labels), counts)

    def test_pairing_is_invariant_to_row_order(self):
        _, meta, values = load(HERE)
        self.assertEqual(control_pairs(meta, values), control_pairs(meta[::-1], values[::-1]))
        with self.assertRaises(ValueError):
            control_pairs(meta[9:], values[9:])
        with self.assertRaises(ValueError):
            control_pairs(meta + meta[:9], list(values) + list(values[:9]))


if __name__ == "__main__":
    unittest.main()
