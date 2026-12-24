"""Train two residual CTC adapters on user-supplied frozen visual features."""

import argparse
import copy
import csv
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from pypinyin import lazy_pinyin
from torch import nn
from torch.nn.utils.rnn import pad_sequence


@lru_cache(None)
def py1(x):
    return lazy_pinyin(x)[0]


def py(x):
    return [py1(c) for c in x]


def ed(a, b):
    d = list(range(len(b) + 1))
    for k, x in enumerate(a):
        last = d
        d = [k + 1]
        for j, y in enumerate(b):
            d.append(min(last[j] + int(x != y), last[j + 1] + 1, d[-1] + 1))
    return d[-1]


def net(k):
    m = nn.Sequential(
        nn.LayerNorm(768, elementwise_affine=False),
        nn.Dropout(0.20),
        nn.Linear(768, 96),
        nn.GELU(),
        nn.Linear(96, k),
    )
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


class Experiment:
    def __init__(self, source: Path, output: Path, hidden):
        self.out = output
        self.hid = hidden
        with np.load(source / "head.npz", allow_pickle=False) as head:
            self.vocab = head["vocab"].tolist()
            self.code = {char: index for index, char in enumerate(self.vocab)}
            self.weight = torch.tensor(head["weight"], dtype=torch.float32)
            self.bias = torch.tensor(head["bias"], dtype=torch.float32)
        size = len(self.vocab)
        if (
            self.weight.shape != (size, 768)
            or self.bias.shape != (size,)
            or self.vocab[:2] != ["<blank>", "<unk>"]
        ):
            raise ValueError(
                "Expected a 768-dimensional CTC head with <blank>, <unk> first."
            )
        self.rows = json.loads((source / "segments.json").read_text(encoding="utf-8"))
        keys = {row["id"] for row in self.rows}
        if len(keys) != len(self.rows) or keys - set(hidden.files):
            raise ValueError("Segment IDs must be unique and match hidden states.")
        if not any(q["split"] == "train" and q["bv"] == "front" for q in self.rows):
            raise ValueError("Missing front training samples.")
        if not any(q["split"] == "dev" for q in self.rows):
            raise ValueError("A development set is required.")
        if not all(q["split"] in ("train", "dev", "test", "within") for q in self.rows):
            raise ValueError("Unknown dataset split.")

    def decode(self, indices):
        # Collapse consecutive repeats before removing blank tokens.
        return "".join(
            self.vocab[token] if len(self.vocab[token]) == 1 else "□"
            for j, token in enumerate(indices)
            if token and (j == 0 or token != indices[j - 1])
        )

    def fit(self, name):
        train = [
            q
            for q in self.rows
            if q["split"] == "train" and (name != "front" or q["bv"] == "front")
        ]
        dev = [q for q in self.rows if q["split"] == "dev"]
        ids = sorted(
            set([0, 1] + [self.code.get(c, 1) for q in train for c in q["text"]])
        )
        lut = {x: j for j, x in enumerate(ids)}
        oov = list(set(range(len(self.vocab))) - set(ids))
        if not oov:
            raise ValueError(
                "This implementation needs at least one class outside the training vocabulary."
            )

        # Group unadapted logits into one loss class but retain their best token for decoding.
        def prep(q):
            h = torch.from_numpy(self.hid[q["id"]]).float()
            L = h @ self.weight.T + self.bias
            other = L[:, oov]
            top, ix = other.max(1)
            x = torch.cat([L[:, ids], other.logsumexp(1, keepdim=True)], 1)
            Y = (
                torch.LongTensor([lut[self.code.get(c, 1)] for c in q["text"]])
                if q["split"] == "train"
                else None
            )
            return (h, x, Y, top, np.array(oov)[ix.numpy()])

        data = {q["id"]: prep(q) for q in train + dev}
        print(name, "train", len(train), "class count", len(ids), flush=True)
        adapter = net(len(ids))
        opt = torch.optim.AdamW(adapter.parameters(), lr=0.0025, weight_decay=0.02)
        # Repetition weights the same-recording training examples more heavily.
        order = [q["id"] for q in train] + [
            q["id"] for q in train if q["bv"] == "front"
        ] * (5 if name != "front" else 2)
        res = []
        best = (1e9, None, None)

        # Select only on development data. Test predictions are generated after both fits.
        def testdev(epoch, loss):
            adapter.eval()
            with torch.no_grad():
                results = {
                    (s, z): [0, 0, 0, 0]
                    for s in ([0] if epoch == 0 else [0.25, 0.5, 1.0, 1.4])
                    for z in ([0] if epoch == 0 else [0, -1.0, 1.0])
                }
                for q in dev:
                    h, x, _, top, oi = data[q["id"]]
                    ref = q["text"]
                    rpy = py(ref)
                    d = adapter(h)
                    for (s, z), cnt in results.items():
                        m = x[:, :-1] + s * d
                        m[:, 0] += z
                        val, ix = m.max(1)
                        full = np.where(
                            val.numpy() >= top.numpy(), np.array(ids)[ix.numpy()], oi
                        )
                        hyp = self.decode(full.tolist())
                        for j, a in enumerate(
                            [len(ref), ed(ref, hyp), ed(rpy, py(hyp)), len(hyp)]
                        ):
                            cnt[j] += a
                scores = [
                    (a + b, a, b, n, r, s, z)
                    for (s, z), (n, a, b, r) in results.items()
                ]
                for _, a, b, n, r, s, z in scores:
                    res.append([epoch, loss, s, z, n, a, b, r])
                win = min(scores)
                print(name, epoch, round(loss, 4), win, flush=True)
                return win

        base = testdev(0, 0)
        for epoch in range(1, 10):
            adapter.train()
            random.shuffle(order)
            losses = []
            for j in range(0, len(order), 8):
                batch = [data[key] for key in order[j : j + 8]]
                input_lengths = [len(x[0]) for x in batch]
                target_lengths = [len(x[2]) for x in batch]
                f, x, y = [torch.cat([q[ii] for q in batch]) for ii in range(3)]
                v = x + nn.functional.pad(adapter(f), (0, 1))
                logp = pad_sequence(v.log_softmax(-1).split(input_lengths))
                loss = nn.functional.ctc_loss(
                    logp, y, input_lengths, target_lengths, zero_infinity=True
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 3)
                opt.step()
                losses.append(float(loss.detach()))
            a = testdev(epoch, float(np.mean(losses)))
            if a[0] < best[0]:
                best = (a[0], (epoch, *a[-2:]), copy.deepcopy(adapter.state_dict()))
        ep, s, z = best[1]
        np.savez(
            self.out / (name + "_adapter.npz"),
            epoch=ep,
            scale=s,
            blank=z,
            ids=ids,
            **{k: t.numpy() for k, t in best[2].items()},
        )
        with open(self.out / (name + "_history.csv"), "w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(
                [
                    "epoch",
                    "train_loss",
                    "scale",
                    "blank_shift",
                    "dev_n",
                    "dev_ed",
                    "dev_per_ed",
                    "dev_output_len",
                ]
            )
            w.writerows(res)
        print("selected", name, best[:2], "base", base, flush=True)

    def loadnet(self, name):
        ck = np.load(self.out / (name + "_adapter.npz"))
        a = net(len(ck["ids"]))
        a.load_state_dict({k: torch.from_numpy(ck[k]) for k in a.state_dict()})
        a.eval()

        def logits(h, base):
            x = base.clone()
            x[:, ck["ids"]] += float(ck["scale"]) * a(h)
            x[:, 0] += float(ck["blank"])
            return x

        return logits

    @torch.no_grad()
    def predict(self):
        nets = {n: self.loadnet(n) for n in ["front", "joint"]}
        ans = {}
        for q in self.rows:
            if q["split"] not in ["test", "within", "dev"]:
                continue
            h = torch.from_numpy(self.hid[q["id"]]).float()
            x = h @ self.weight.T + self.bias
            ans[q["id"]] = {
                k: self.decode(v.argmax(1).tolist())
                for k, v in dict(
                    base=x, **{n: f(h, x) for n, f in nets.items()}
                ).items()
            }
        p = self.out / "predictions_lock.json"
        p.write_text(json.dumps(ans, ensure_ascii=False, indent=1), encoding="utf-8")
        print(hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Directory of head.npz, hidden.npz, segments.json",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New or empty output directory"
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or (
        args.output.exists()
        and (not args.output.is_dir() or any(args.output.iterdir()))
    ):
        parser.error("Choose a separate, empty output directory.")
    torch.set_num_threads(5)
    torch.manual_seed(83)
    random.seed(83)
    with np.load(args.input / "hidden.npz", allow_pickle=False) as hidden:
        experiment = Experiment(args.input, args.output, hidden)
        args.output.mkdir(exist_ok=True, parents=True)
        for name in ("front", "joint"):
            experiment.fit(name)
        experiment.predict()


if __name__ == "__main__":
    main()
