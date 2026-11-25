"""
Lab 7 - extra evidence for Task 4: is the KD vs plain-student gap real or seed noise?

Loads the trained teacher from results/models/baseline.pt (run lab07_compression.py first),
then trains the ~100k student with and without the teacher for several seeds and reports
mean +/- std. Same architecture, optimiser, epochs, T and alpha as the main script.

    python lab07_kd_seeds.py --seeds 1 2 3 4
"""
import argparse
import os
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import FashionMNIST

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="./data")
p.add_argument("--out", default="./results")
p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--T", type=float, default=4.0)
p.add_argument("--alpha", type=float, default=0.5)
args = p.parse_args()


class CNN(nn.Module):  # identical to lab07_compression.py
    def __init__(self, c1=16, c2=32, c3=64, hidden=300, p_drop=0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.drop = nn.Dropout(p_drop)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


def load():
    tr = FashionMNIST(args.data_dir, train=True, download=True)
    te = FashionMNIST(args.data_dir, train=False, download=True)
    f = lambda d: ((d.float() / 255.0 - 0.2860) / 0.3530).unsqueeze(1)
    return f(tr.data), tr.targets.clone(), f(te.data), te.targets.clone()


Xtr, Ytr, Xte, Yte = load()


@torch.no_grad()
def accuracy(m):
    m.eval()
    return sum((m(Xte[i:i + 1000]).argmax(1) == Yte[i:i + 1000]).sum().item()
               for i in range(0, len(Xte), 1000)) / len(Xte)


def kd_loss(s, t, y, T, a):
    kl = F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="batchmean")
    return a * F.cross_entropy(s, y) + (1 - a) * T * T * kl


def train(m, t_logits=None, seed=0):
    torch.manual_seed(seed)  # same batch order for both students of a seed
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(args.epochs):
        m.train()
        idx = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            j = idx[i:i + 128]
            out = m(Xtr[j])
            loss = F.cross_entropy(out, Ytr[j]) if t_logits is None else \
                kd_loss(out, t_logits[j], Ytr[j], args.T, args.alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return accuracy(m)


teacher = CNN(16, 32, 64, 300)
teacher.load_state_dict(torch.load(os.path.join(args.out, "models", "baseline.pt")))
teacher.eval()
with torch.no_grad():
    t_logits = torch.cat([teacher(Xtr[i:i + 1000]) for i in range(0, len(Xtr), 1000)])
print(f"teacher acc {accuracy(teacher):.4f}")

rows = []
for s in args.seeds:
    t0 = time.time()
    torch.manual_seed(s)
    plain = CNN(8, 16, 32, 60)
    torch.manual_seed(s)
    kd = CNN(8, 16, 32, 60)          # same initial weights as `plain`
    a_plain = train(plain, None, s)
    a_kd = train(kd, t_logits, s)
    rows.append((s, a_plain, a_kd))
    print(f"seed {s}: plain {a_plain:.4f}  KD {a_kd:.4f}  diff {a_kd - a_plain:+.4f}  ({time.time() - t0:.0f}s)",
          flush=True)

P = [r[1] * 100 for r in rows]
K = [r[2] * 100 for r in rows]
D = [k - q for k, q in zip(K, P)]
sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
lines = [f"## Distillation across seeds (T={args.T:g}, alpha={args.alpha}, {args.epochs} epochs)\n",
         "| seed | plain student % | KD student % | KD - plain (pp) |", "|---|---|---|---|"]
lines += [f"| {s} | {a * 100:.2f} | {b * 100:.2f} | {(b - a) * 100:+.2f} |" for s, a, b in rows]
lines.append(f"| **mean +/- std** | **{statistics.mean(P):.2f} +/- {sd(P):.2f}** | "
             f"**{statistics.mean(K):.2f} +/- {sd(K):.2f}** | **{statistics.mean(D):+.2f} +/- {sd(D):.2f}** |")
with open(os.path.join(args.out, "kd_seeds.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
