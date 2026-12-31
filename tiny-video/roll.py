# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch"]
# ///
"""Make tiny videos of a rolling ball: frame by frame, or as one clip.

Trains two small diffusion models in under a minute. No download and no API key.

    uv run roll.py
    uv run roll.py --frames 5 --clips 3
"""

import argparse

import torch
from torch import nn

WIDE, STEPS = 16, 40
left = torch.cos(torch.linspace(0, 1.54, STEPS + 1)) ** 2
added = (1 - left[1:] / left[:-1]).clamp(max=0.95)  # noise added in each step
left = torch.cumprod(1 - added, 0)  # how much of the original is left


def real_clips(n, frames):
    """A ball that rolls one place per frame, to the right or to the left."""
    start = torch.randint(0, WIDE - frames + 1, (n, 1))
    place = start + torch.arange(frames)
    back = torch.rand(n) < 0.5
    place[back] = WIDE - 1 - place[back]
    return 2.0 * nn.functional.one_hot(place, WIDE) - 1


def train(examples, size, rounds=4000):
    """Spoil real examples with noise, and learn to guess that noise."""
    net = nn.Sequential(
        nn.Linear(size + 1, 512), nn.SiLU(),
        nn.Linear(512, 512), nn.SiLU(),
        nn.Linear(512, size))
    learn = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(rounds):
        x = examples(256).reshape(256, size)
        t, noise = torch.randint(STEPS, (256, 1)), torch.randn(256, size)
        mix = left[t].sqrt() * x + (1 - left[t]).sqrt() * noise
        loss = ((net(torch.cat([mix, t / STEPS], 1)) - noise) ** 2).mean()
        learn.zero_grad()
        loss.backward()
        learn.step()
    return net


@torch.no_grad()
def create(net, n, size):
    """Start with pure noise and take a little of it away, again and again."""
    x = torch.randn(n, size)
    for t in reversed(range(STEPS)):
        guess = net(torch.cat([x, torch.full((n, 1), t / STEPS)], 1))
        x = (x - added[t] / (1 - left[t]).sqrt() * guess) / (1 - added[t]).sqrt()
        if t > 0:
            x += added[t].sqrt() * torch.randn(n, size)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--frames", type=int, default=8, help="2 to 16 frames per clip")
    parser.add_argument("--clips", type=int, default=2, help="how many clips to show, 1 to 5")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not (2 <= args.frames <= WIDE and 1 <= args.clips <= 5):
        parser.error("use 2 to 16 frames and 1 to 5 clips")

    frames, n = args.frames, 500
    torch.manual_seed(args.seed)
    single = train(lambda k: real_clips(k, frames)[:, 0], WIDE)
    whole = train(lambda k: real_clips(k, frames), frames * WIDE)
    ways = {
        "Made frame by frame": create(single, n * frames, WIDE),
        "Made as one clip": create(whole, n, frames * WIDE),
    }
    for name, video in ways.items():
        ball = video.view(n, frames, WIDE).argmax(2)
        step = ball.diff(dim=1)
        rolls = ((step == 1).all(1) | (step == -1).all(1)).float().mean()
        print(f"\n{name}: {rolls:.0%} of {n} clips roll like a ball")
        for frame in range(frames):
            print("  " + "  ".join("|" + " " * p + "o" + " " * (WIDE - 1 - p) + "|"
                                   for p in ball[: args.clips, frame].tolist()))


if __name__ == "__main__":
    main()
