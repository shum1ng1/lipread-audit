"""Regression checks for the five-syllable control experiment."""
import itertools
import unittest

import numpy as np

from controls.replay import HERE, comparisons
from reproduce import load


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.meta, cls.scores = load(HERE)

    def test_settings_and_symbols(self):
        fixed = [r for r in self.meta if r["left_ms"] == r["right_ms"] == 0]
        grid = {(float(r["stretch"]), r["crop"], r["encoder"], int(r["offset_ms"]),
                 int(r["mirror"])) for r in fixed}
        self.assertEqual(grid, set(itertools.product(
            (1.9, 2.0, 2.1), ("personal", "smooth"), ("full", "chunked"), (0, 10), (0, 1))))
        labels = {"_"}
        for item in self.config["candidates"]:
            tokens = item["pinyin"].split()
            self.assertEqual(len(tokens), 5)
            labels.update(tokens)
        with np.load(HERE / "pair.npz", allow_pickle=False) as data:
            self.assertEqual(set(data.files), {"t", "p", "symbols", "offsets"})
            self.assertEqual(set(data["symbols"]), labels)
            self.assertEqual(data["p"].shape, (1464, 15))
            self.assertGreaterEqual(data["t"].min(), 66.151)
            self.assertLess(data["t"].max(), 66.763)

    def test_three_contrasts(self):
        self.assertEqual(self.scores.shape, (432, 4))
        counts = comparisons(self.meta[::-1], self.scores[::-1])
        self.assertEqual(len(counts), 9)
        for result in counts.values():
            self.assertEqual(result, [(48, 0), (34, 0), (48, 0)])
        fixed = [i for i, r in enumerate(self.meta) if r["left_ms"] == r["right_ms"] == 0]
        np.testing.assert_allclose(self.scores[fixed[0]],
                                   [-9.737890, -19.181599, -9.578737, -8.702358], atol=1e-6)
        for mirror, expected in (("0", 13), ("1", 21)):
            scores = self.scores[[i for i in fixed if self.meta[i]["mirror"] == mirror]]
            self.assertEqual(sum(scores[:, 2] > scores[:, 0]), expected)

    def test_missing_or_repeated_view_is_rejected(self):
        with self.assertRaises(ValueError):
            comparisons(self.meta[1:], self.scores[1:])
        with self.assertRaises(ValueError):
            comparisons(self.meta + self.meta[:1], np.vstack((self.scores, self.scores[:1])))


if __name__ == "__main__":
    unittest.main()
