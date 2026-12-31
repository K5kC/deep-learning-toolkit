# Tiny GNN

A karate club splits in two. Find out who goes where, from two known members and the
friendships.

## Works With

Python and PyTorch. The data is a real club that Wayne Zachary studied in the 1970s, and
it comes with networkx. No API key.

## Run

Uses [uv](https://docs.astral.sh/uv/), which installs the dependencies on the fly.

```bash
cd tiny-gnn

uv run club.py
uv run club.py --known 16 26         # start with two members at the edge
uv run club.py --rounds 12
```

Members have numbers from 0 to 33. The teacher is 0 and the president is 33:

```text
Known: 0, 33. To find: 32 members
rounds  without links  with links
     1            50%         97%
     2            52%         95%
     3            51%         96%
     6            50%         94%

Hardest members:
  8: wrong in 99% of the runs, 2 of 5 friends went the same way
  2: wrong in 39% of the runs, 6 of 10 friends went the same way
  19: wrong in 5% of the runs, 2 of 3 friends went the same way
```

- **without links:** the same network, but nobody has friends. It can only guess.
- **rounds:** how often everyone asks their friends.
- **Member 8** goes against most friends, so the network gets it wrong.

If you start with members 16 and 26 instead, it finds only 74% to 84%. It matters who you
know. Your numbers may differ slightly.

## Best For

- Seeing what connections add to a prediction
- Reading a whole graph neural network in one short file
