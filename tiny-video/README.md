# Tiny Video

Make tiny videos of a rolling ball, and see why a video model must make all frames
together.

## Works With

Python and PyTorch. It trains two small diffusion models in under a minute on a laptop.
No model to download and no API key.

## Run

Uses [uv](https://docs.astral.sh/uv/), which installs the dependencies on the fly.

```bash
cd tiny-video

uv run roll.py
uv run roll.py --frames 5 --clips 3
```

Each line is one frame. Read from top to bottom:

```text
Made frame by frame: 0% of 500 clips roll like a ball
  |            o   |  |       o        |
  |          o     |  |         o      |
  |       o        |  |  o             |
  |     o          |  |       o        |
  |      o         |  |             o  |
  |        o       |  |     o          |
  |       o        |  |     o          |
  |           o    |  |       o        |

Made as one clip: 87% of 500 clips roll like a ball
  |         o      |  |             o  |
  |        o       |  |            o   |
  |       o        |  |           o    |
  |      o         |  |          o     |
  |     o          |  |         o      |
  |    o           |  |        o       |
  |   o            |  |       o        |
  |  o             |  |      o         |
```

Both models learn from the same rolling balls. The first one sees single frames, so it
can't know which way the ball was going. The second one sees whole clips.

Real video models work on the same idea, with far more data. They also squeeze the video
first and use a transformer.

## Best For

- Understanding why a video isn't just many pictures
- Trying other clip lengths
