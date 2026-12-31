# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scikit-learn", "torch"]
# ///
"""Change a picture of a digit a little, so that a network reads it wrongly.

Uses the small digit images that come with scikit-learn. No download and no API key.

    uv run fool.py                    # one digit, before and after
    uv run fool.py --digit 5 --change 0.1
    uv run fool.py --table            # random changes, attacks and a hardened network
"""

import argparse

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.functional import cross_entropy


def load():
    X, y = load_digits(return_X_y=True)
    X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y)
    return train_test_split(X, y, test_size=500, random_state=0)


def attack(model, x, y, change):
    """Move every pixel by at most `change`, in the direction that hurts most."""
    x = x.clone().requires_grad_()
    grad, = torch.autograd.grad(cross_entropy(model(x), y), x)
    return (x + change * grad.sign()).clamp(0, 1).detach()


def train(X, y, harden=None):
    """harden=0.15 trains on attacked pictures instead of the normal ones."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    learn = torch.optim.Adam(model.parameters(), 0.01)
    for _ in range(300):
        x = attack(model, X, y, harden) if harden else X
        learn.zero_grad()
        cross_entropy(model(x), y).backward()
        learn.step()
    return model


def rows(picture):
    signs = " .:-=+*#%@"
    return ["".join(signs[int(v * 9.99)] * 2 for v in row) for row in picture.view(8, 8).tolist()]


def answer(model, picture):
    odds = model(picture[None]).softmax(1)[0]
    return f"{odds.argmax().item()} ({odds.max().item():.0%} sure)"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--digit", type=int, choices=range(10), default=8)
    parser.add_argument("--change", type=float, default=0.15, help="0 to 1, black to white is 1")
    parser.add_argument("--table", action="store_true", help="measure 500 pictures")
    args = parser.parse_args()
    if not 0 <= args.change <= 1:
        parser.error("--change must be between 0 and 1")

    X, X_test, y, y_test = load()
    model = train(X, y)

    if args.table:
        hardened = train(X, y, harden=0.15)
        right = lambda m, x: (m(x).argmax(1) == y_test).float().mean().item()
        coin = torch.randint(0, 2, X_test.shape) * 2 - 1
        print("change  random  attack  hardened")
        for change in (0, 0.05, 0.1, 0.15, 0.2):
            print(f"{change:6.2f}"
                  f"{right(model, (X_test + change * coin).clamp(0, 1)):8.0%}"
                  f"{right(model, attack(model, X_test, y_test, change)):8.0%}"
                  f"{right(hardened, attack(hardened, X_test, y_test, change)):10.0%}")
        return

    good = (y_test == args.digit) & (model(X_test).argmax(1) == y_test)
    picture, truth = X_test[good][:1], y_test[good][:1]
    changed = attack(model, picture, truth, args.change)
    print(f"{'before':20}after")
    for a, b in zip(rows(picture[0]), rows(changed[0])):
        print(f"{a:20}{b}".rstrip())
    print(f"\nThe network reads: {answer(model, picture[0])}, then {answer(model, changed[0])}")


if __name__ == "__main__":
    main()
