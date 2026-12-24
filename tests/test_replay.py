import itertools
import unittest

import numpy as np

import mirror
from reproduce import ctc, load
from validation.score import load_counts
from reproduce import DATA


class CtcTests(unittest.TestCase):
    def test_exhaustive_small_alphabet(self):
        p = np.array([[.1, .2, .7], [.4, .3, .3], [.5, .2, .3], [.2, .4, .4]])
        # Enumerate every path, collapse adjacent repeats first, then remove blanks.
        for target in ([1], [1, 1], [1, 2], [2, 1, 2]):
            lengths = np.arange(1, 5)
            z = ctc(np.stack([np.log(p)] * 4), lengths, target)
            for n, score in zip(lengths, z):
                total = 0.0
                for path in itertools.product(range(3), repeat=n):
                    decoded = [x for x, _ in itertools.groupby(path) if x]
                    if decoded == target:
                        total += np.prod([p[i, x] for i, x in enumerate(path)])
                self.assertAlmostEqual(np.exp(score), total)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.meta, cls.values = load()

    def test_original_summary(self):
        self.assertEqual(self.values.shape, (1188, 2))
        np.testing.assert_allclose(np.median(self.values, axis=0),
                                   [-34.4362, -34.4587], atol=0.00006)

    def test_pairing(self):
        pairs = mirror.paired(self.meta[::-1], self.values[::-1])
        result = mirror.summarize(pairs)
        self.assertEqual(result["pairs"], 66)
        self.assertEqual(result["A_to_B"] + result["B_to_A"], 51)
        self.assertEqual(result["tie_in_either"], 0)
        with self.assertRaises(ValueError):
            mirror.paired(self.meta[9:], self.values[9:])

    def test_validation(self):
        totals = load_counts(DATA.parent / "validation" / "counts.csv")
        self.assertEqual(totals["test", "base"].char_edits, 1051)
        self.assertEqual(totals["test", "joint"].char_edits, 1023)
        self.assertEqual(totals["test", "joint"].n, 1199)


if __name__ == "__main__":
    unittest.main()
