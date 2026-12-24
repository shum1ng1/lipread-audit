"""Score two fixed pinyin hypotheses on the same time-dependent CTC outputs."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def ctc(logp, lengths, tokens):
    """Batched CTC forward sum. Axis order is batch, time, symbol. Blank = 0."""
    if not tokens or 0 in tokens:
        raise ValueError("Expected a non-empty sequence of non-blank tokens")
    labels = np.zeros(2 * len(tokens) + 1, dtype=int)
    labels[1::2] = tokens
    # A jump over the blank is legal only when neighbouring labels differ.
    jump = np.flatnonzero((labels[2:] != 0) & (labels[2:] != labels[:-2])) + 2
    state = np.full((len(logp), len(labels)), -np.inf)
    state[:, 0] = 0.0
    for t in range(logp.shape[1]):
        nxt = state.copy()
        nxt[:, 1:] = np.logaddexp(nxt[:, 1:], state[:, :-1])
        nxt[:, jump] = np.logaddexp(nxt[:, jump], state[:, jump - 2])
        nxt += logp[:, t, :][:, labels]
        state = np.where((lengths > t)[:, None], nxt, state)
    return np.logaddexp(state[:, -1], state[:, -2])


def load(folder=DATA):
    config = json.loads((folder / "pair.json").read_text(encoding="utf-8"))
    with (folder / "views.csv").open(encoding="utf-8", newline="") as f:
        views = list(csv.DictReader(f))
    with np.load(folder / "pair.npz", allow_pickle=False) as z:
        times, offsets, symbols = z["t"], z["offsets"], z["symbols"].tolist()
        p = z["p"].astype(np.float64)
    if (offsets[0] != 0 or offsets[-1] != len(times) or len(views) + 1 != len(offsets)
            or p.shape != (len(times), len(symbols)) or not np.all(np.isfinite(p))
            or np.min(p) < 0 or np.max(p.sum(axis=1)) > 1.00001 or symbols[0] != "_"):
        raise ValueError("Inconsistent posterior table")
    # Unselected labels were removed. Re-normalization would change the scores.
    lp = np.log(np.maximum(p, 1e-36))
    sequences = [[symbols.index(s) for s in row["pinyin"].split()]
                 for row in config["candidates"]]
    windows, metadata = [], []
    for view, i, j in zip(views, offsets, offsets[1:]):
        t = times[i:j]
        if not np.all(np.diff(t) > 0):
            raise ValueError("Expected increasing timestamps within each view")
        for a, b in product(config["shifts_ms"], repeat=2):
            keep = (t >= config["start"] + a / 1000) & (t < config["end"] + b / 1000)
            windows.append(lp[i:j][keep])
            metadata.append(dict(view, left_ms=a, right_ms=b))
    lengths = np.array(list(map(len, windows)))
    padded = np.zeros((len(windows), max(lengths), len(symbols)))
    for i, w in enumerate(windows):
        padded[i, :len(w)] = w
    values = np.column_stack([ctc(padded, lengths, seq) for seq in sequences])
    return config, metadata, values


def summarize(metadata, values):
    groups = np.array([r["group"] for r in metadata])
    return {name: np.median(values[groups == name], axis=0) for name in np.unique(groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Write all paired scores to a new CSV")
    args = parser.parse_args()
    config, meta, values = load()
    print(f"{len(set(r['view'] for r in meta))} views, {len(meta)} paired comparisons")
    for cand, x in zip(config["candidates"], values.T):
        q1, m, q3 = np.percentile(x, [25, 50, 75])
        print(f"{cand['text']}  median {m:.4f}  IQR [{q1:.2f}, {q3:.2f}]")
    print("Group        A        B      A-B  (difference of medians)")
    for g, (a, b) in summarize(meta, values).items():
        print(f"{g:>5} {a:8.2f} {b:8.2f} {a-b:+8.2f}")
    a, b = values.T
    print(f"Paired comparisons  A>B {sum(a>b)}  B>A {sum(b>a)}  ties {sum(a==b)}")
    print("These are correlated re-scorings of one clip. No true transcript is available.")
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([*meta[0], "A", "B"])
            for row, pair in zip(meta, values):
                writer.writerow([*row.values(), *pair])


if __name__ == "__main__":
    main()
