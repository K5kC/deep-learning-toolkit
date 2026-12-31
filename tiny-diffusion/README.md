# Tiny Diffusion

Train a small diffusion model that turns random dots into a shape, and watch it happen
step by step.

Image generators such as Stable Diffusion work on the same idea, with pixels instead of
dots and a far larger network.

## Works With

Python and PyTorch. No model to download and no API key. It takes well under a minute on
a laptop.

## Run

Uses [uv](https://docs.astral.sh/uv/), which installs the dependencies on the fly.

```bash
cd tiny-diffusion

uv run draw.py                    # a ring
uv run draw.py --shape moons      # or cross
uv run draw.py --steps 5          # what happens with too few steps?
```

It starts with a cloud of dots, prints a few moments on the way, and ends with:

```text
0 steps left, average distance to the shape 0.06
                ..:+#::...
           ..#############+..
         .:###+  .      .:###:.
        .###..             .###:
       .###.                 ###.
       .##.                  .##:
      .:##.             .    .###
      .+##.                  .##:
       .##+.                 ###.
        .###: .            .###
         .:###+...      .:###:
           ..##############.
                .:#++:+.
```

With `--shape moons --steps 5`, many dots end up between the moons. The model has to take
away too much noise at once.

## Best For

- Seeing how something ordered can come out of pure noise
- Trying how many steps are enough
- Reading a whole diffusion model in one short file
