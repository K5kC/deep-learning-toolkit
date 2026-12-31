# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scikit-learn", "torch"]
# ///
"""Teach a trained network something new with LoRA: a small add-on, not new weights.

The network can read digits. Then every picture is turned on its side. Uses the small
digit images that come with scikit-learn. No download and no API key.

    uv run lora.py
    uv run lora.py --rank 1 2 4 8 16
    uv run lora.py --examples 100
"""

import argparse
import copy

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.functional import cross_entropy


class LoRA(nn.Module):
    """Keeps a trained layer as it is and adds two thin matrices, A and B, next to it."""

    def __init__(self, layer, rank, alpha=8):
        super().__init__()
        self.layer = layer.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(rank, layer.in_features) / layer.in_features**0.5)
        self.B = nn.Parameter(torch.zeros(layer.out_features, rank))  # starts by adding nothing
        self.scale = alpha / rank

    def forward(self, x):
        return self.layer(x) + self.scale * x @ self.A.T @ self.B.T

    def merge(self):
        """One normal layer that gives the same answers."""
        layer = copy.deepcopy(self.layer)
        layer.weight.data += self.scale * self.B.data @ self.A.data
        return layer


def add_lora(model, rank):
    model = copy.deepcopy(model)
    return nn.Sequential(*(LoRA(m, rank) if isinstance(m, nn.Linear) else m for m in model))


def merge(model):
    return nn.Sequential(*(m.merge() if isinstance(m, LoRA) else m for m in model))


def train(model, X, y, rounds=300, rate=0.005):
    weights = [p for p in model.parameters() if p.requires_grad]
    learn = torch.optim.Adam(weights, rate)
    for _ in range(rounds):
        learn.zero_grad()
        cross_entropy(model(X), y).backward()
        learn.step()
    return sum(p.numel() for p in weights)


def turn(X):
    return X.view(-1, 8, 8).rot90(1, (1, 2)).reshape(-1, 64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rank", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--examples", type=int, default=500, help="turned pictures to learn from")
    args = parser.parse_args()
    if min(args.rank) < 1 or not 1 <= args.examples <= 1297:
        parser.error("use a rank of 1 or more, and 1 to 1297 examples")

    X, y = load_digits(return_X_y=True)
    X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
    X, X_test, y, y_test = train_test_split(X, y, test_size=500, random_state=0)
    few, few_y = turn(X[:args.examples]), y[:args.examples]

    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    total = train(base, X, y)

    def line(name, model, trained):
        with torch.no_grad():
            normal, turned = ((model(x).argmax(1) == y_test).float().mean().item()
                              for x in (X_test, turn(X_test)))
        print(f"{name:22}{trained:9,}{trained / total:8.1%}{turned:9.0%}{normal:9.0%}")

    print(f"{'':22}{'trained':>9}{'share':>8}{'turned':>9}{'normal':>9}")
    line("before", base, 0)
    full = copy.deepcopy(base)
    line("train everything", full, train(full, few, few_y))
    for rank in args.rank:
        model = add_lora(base, rank)
        trained = train(model, few, few_y)
        line(f"LoRA, rank {rank}", model, trained)
    line("add-on taken off", base, 0)

    with torch.no_grad():
        same = torch.allclose(merge(model)(X_test), model(X_test), atol=1e-3)
    print(f"\nMerged into one normal network, it gives the same answers: {'yes' if same else 'no'}")


if __name__ == "__main__":
    main()
