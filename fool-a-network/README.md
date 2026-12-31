# Fool a Network

Change a picture of a digit a little, so that a network reads it wrongly.

## Works With

Python, PyTorch and the small digit images that come with scikit-learn. No download and
no API key.

## Run

Uses [uv](https://docs.astral.sh/uv/), which installs the dependencies on the fly.

```bash
cd fool-a-network

uv run fool.py                    # one digit, before and after
uv run fool.py --digit 5 --change 0.1
uv run fool.py --table            # measure 500 pictures
```

No pixel moves by more than 0.15, where 1 is the way from black to white:

```text
before              after
    @@%%..            ::@@##    ....
  --%%    ....        ++##  ..    ..
  ..@@....%%..        ::@@--::@@  ..
    **%%@@++        ....%%##@@##....
    ==@@**          ....++%%%%......
    @@%%%%          ....##@@@@
  ..@@::@@..        ..::##--@@    ..
    @@@@##              @@%%++    ..

The network reads: 8 (100% sure), then 4 (100% sure)
```

You still see an 8. With `--table`, you see how many pictures it reads correctly:

```text
change  random  attack  hardened
  0.00     97%     97%       98%
  0.05     96%     75%       95%
  0.10     93%     33%       88%
  0.15     89%     13%       73%
  0.20     82%      7%       53%
```

Random changes hardly matter. Changes chosen to hurt do. The last column is a network that
practised on attacked pictures: it holds up better, but it isn't safe.

The attack looks inside the network, so it works on a network you have. It is meant for
testing your own.

## Best For

- Seeing that "100% sure" doesn't mean right
- Testing how much a small network of yours can take
