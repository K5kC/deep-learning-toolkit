# First Network

Train a small neural network in PyTorch to read handwritten digits, in a few seconds on a laptop.

## Works With

Python and PyTorch. The 1,797 small digit pictures come with scikit-learn. No graphics
chip, no model to download and no API key.

## Run

Uses [uv](https://docs.astral.sh/uv/), which installs the dependencies on the fly.

```bash
cd first-network

uv run train.py
```

It prints the share of 360 test pictures the network reads correctly:

```text
before: 4.2% right
round 1: 81.4% right
round 2: 89.2% right
round 5: 93.3% right
round 10: 95.3% right
round 20: 96.9% right
loaded from file: 96.9% right
```

The network is saved as `digits.pt` in the current folder. Your numbers may differ slightly.

## Best For

- Seeing the five training steps in a short, complete program
- A starting point for your own network
