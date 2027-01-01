# deep-learning-toolkit

Small deep learning experiments you can run on a laptop — by [@k5kc_](https://www.youtube.com/@k5kc_)

Train a tiny network, change something and see what happens. No GPU, no API key and no
model to download.

---

## What's Inside

### How networks learn

| Folder | What you can do |
|---|---|
| [first-network/](first-network/) | Train your first PyTorch network to read digits |
| [skip-connections/](skip-connections/) | Train a deep network with and without skip connections |
| [transfer-learning/](transfer-learning/) | Reuse what a network learned from some digits to read others |
| [tiny-lora/](tiny-lora/) | Teach a trained network something new with a small add-on |

### Images

| Folder | What you can do |
|---|---|
| [cnn-calculator/](cnn-calculator/) | See the output size, parameters and memory of every layer |
| [fool-a-network/](fool-a-network/) | Change a picture a little so that a network reads it wrongly |

### Graphs

| Folder | What you can do |
|---|---|
| [tiny-gnn/](tiny-gnn/) | Find out who goes where when a karate club splits |

### Transformers and generative models

| Folder | What you can do |
|---|---|
| [tiny-transformer/](tiny-transformer/) | Train a complete transformer, then take a part away |
| [tiny-diffusion/](tiny-diffusion/) | Turn random dots into a shape, step by step |
| [tiny-video/](tiny-video/) | Make a ball roll, frame by frame or as one clip |

---

## How to Run an Example

Every folder has its own README and one short script. You need
[uv](https://docs.astral.sh/uv/), which installs the rest on the fly:

```bash
git clone https://github.com/K5kC/deep-learning-toolkit.git
cd deep-learning-toolkit/tiny-diffusion
uv run draw.py
```

The first run takes longer, because it has to install PyTorch.

Looking for prompts, agents or tools for language models? See
[ai-toolkit](https://github.com/K5kC/ai-toolkit).

---

## License

MIT — use freely, no credit required (but appreciated).

Follow for more: YouTube / TikTok / Instagram / X → **@k5kc_**
