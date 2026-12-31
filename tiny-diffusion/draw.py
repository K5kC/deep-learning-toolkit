# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch"]
# ///
"""Train a tiny diffusion model that turns random dots into a shape.

It takes well under a minute on a laptop. No download of a model and no API key.

    uv run draw.py                    # a ring
    uv run draw.py --shape moons      # or cross
    uv run draw.py --steps 5          # what happens with too few steps?
"""

import argparse

import torch
from torch import nn


def ring(n):
    angle = torch.rand(n) * 2 * torch.pi
    return torch.stack([angle.cos(), angle.sin()], 1) * 1.4


def moons(n):
    angle = torch.rand(n) * torch.pi
    upper = torch.rand(n) < 0.5
    x = torch.where(upper, angle.cos() - 0.5, 0.5 - angle.cos())
    y = torch.where(upper, angle.sin() - 0.25, 0.25 - angle.sin())
    return torch.stack([x, y], 1) * 1.3


def cross(n):
    along = torch.rand(n) * 3 - 1.5
    side = torch.where(torch.rand(n) < 0.5, 1.0, -1.0)
    return torch.stack([along, along * side], 1)


SHAPES = {"ring": ring, "moons": moons, "cross": cross}


def real_dots(shape, n):
    return SHAPES[shape](n) + 0.06 * torch.randn(n, 2)


class GuessNoise(nn.Module):
    """Sees noisy dots and how far along they are, and guesses the noise in them."""

    def __init__(self, size=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(8, size), nn.SiLU(),
            nn.Linear(size, size), nn.SiLU(),
            nn.Linear(size, size), nn.SiLU(),
            nn.Linear(size, 2))

    def forward(self, dots, time):  # time: 0 = clean, 1 = only noise
        waves = [f(k * time) for k in (1, 2, 4) for f in (torch.sin, torch.cos)]
        return self.layers(torch.cat([dots, torch.stack(waves, 1)], 1))


def plan(steps):
    """How much noise each step adds, and how much of the original is left after it."""
    left = torch.cos(torch.linspace(0, 1, steps + 1) * torch.pi / 2 * 0.98) ** 2
    added = (1 - left[1:] / left[:-1]).clamp(max=0.95)
    return added, torch.cumprod(1 - added, 0)


def train(shape, steps, rounds=4000):
    model = GuessNoise()
    learn = torch.optim.Adam(model.parameters(), 2e-3)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(learn, rounds)
    _, left = plan(steps)
    for _ in range(rounds):
        dots, noise = real_dots(shape, 512), torch.randn(512, 2)
        t = torch.randint(steps, (512,))
        keep = left[t][:, None]
        noisy = keep.sqrt() * dots + (1 - keep).sqrt() * noise
        loss = ((model(noisy, (t + 1) / steps) - noise) ** 2).mean()
        learn.zero_grad()
        loss.backward()
        learn.step()
        slower.step()
    return model


@torch.no_grad()
def create(model, steps, n=3000):
    """Start with pure noise and take some of it away, again and again."""
    added, left = plan(steps)
    dots = torch.randn(n, 2)
    yield steps, dots
    for t in reversed(range(steps)):
        guess = model(dots, torch.full((n,), (t + 1) / steps))
        dots = (dots - added[t] / (1 - left[t]).sqrt() * guess) / (1 - added[t]).sqrt()
        if t > 0:
            dots = dots + added[t].sqrt() * torch.randn(n, 2)
        yield t, dots


def show(dots, width=36, height=17, edge=2.2):
    counts = torch.zeros(height, width)
    for x, y in dots.tolist():
        column = int((x + edge) / (2 * edge) * width)
        row = int((edge - y) / (2 * edge) * height)
        if 0 <= column < width and 0 <= row < height:
            counts[row, column] += 1
    signs = " .:+#"
    for row in counts:
        print("  " + "".join(signs[min(4, int((c / 5).ceil()))] for c in row).rstrip())


def distance(dots, shape):
    """How far is a created dot from the nearest real one, on average?"""
    return torch.cdist(dots, SHAPES[shape](3000)).min(1).values.mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shape", choices=SHAPES, default="ring")
    parser.add_argument("--steps", type=int, default=50, help="steps from noise to shape")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be 2 or more")

    torch.manual_seed(args.seed)
    model = train(args.shape, args.steps)
    stops = {args.steps, args.steps // 2, args.steps // 5, 0}
    for left, dots in create(model, args.steps):
        if left in stops:
            print(f"\n{left} steps left, average distance to the shape {distance(dots, args.shape):.2f}")
            show(dots)


if __name__ == "__main__":
    main()
