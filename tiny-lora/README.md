# Tiny LoRA

Teach a trained network something new with a small add-on, and leave its own weights
alone.

The network can read digits. Then every picture is turned on its side.

## Works With

Python, PyTorch and the small digit images that come with scikit-learn. No download and
no API key.

## Run

Uses [uv](https://docs.astral.sh/uv/), which installs the dependencies on the fly.

```bash
cd tiny-lora

uv run lora.py
uv run lora.py --rank 1 2 4 8 16
uv run lora.py --examples 100     # with fewer turned pictures to learn from
```

Output with five ranks:

```text
                        trained   share   turned   normal
before                        0    0.0%       9%      97%
train everything         85,002  100.0%      96%      23%
LoRA, rank 1              1,098    1.3%      83%      18%
LoRA, rank 2              2,196    2.6%      89%      45%
LoRA, rank 4              4,392    5.2%      90%      38%
LoRA, rank 8              8,784   10.3%      91%      38%
LoRA, rank 16            17,568   20.7%      91%      35%
add-on taken off              0    0.0%       9%      97%

Merged into one normal network, it gives the same answers: yes
```

- **turned** and **normal** show how many pictures it reads correctly.
- Rank 4 trains 5% of the numbers and gets most of the gain. A higher rank adds little here.
- Training everything is still the best at the new task.
- Both ways make it worse at normal pictures. But you can take the add-on off, and the old
  network is back.

This network is tiny. In a large language model, the add-on is a much smaller share.

## Best For

- Understanding what LoRA trains and what it leaves alone
- Trying how much a higher rank brings
