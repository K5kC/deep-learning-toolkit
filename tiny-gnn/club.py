# /// script
# requires-python = ">=3.10"
# dependencies = ["networkx", "numpy", "torch"]
# ///
"""A karate club splits in two. Can a graph neural network tell who goes where?

Uses the real club that Wayne Zachary studied, which comes with networkx. Members have
numbers from 0 to 33. The teacher is 0, the president is 33. No API key.

    uv run club.py
    uv run club.py --known 16 26         # start with two members at the edge
    uv run club.py --rounds 12
"""

import argparse

import networkx as nx
import torch
from torch import nn


def average(links):
    """Everyone takes the average of their own numbers and those of their friends."""
    links = links + torch.eye(len(links))
    return links / links.sum(1, keepdim=True)


class GNN(nn.Module):
    def __init__(self, people, rounds, size=16):
        super().__init__()
        sizes = [people] + [size] * rounds
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.last = nn.Linear(size, 2)

    def forward(self, who):
        x = torch.eye(len(who))  # at first, everyone is only a number
        for layer in self.layers:
            x = torch.relu(who @ layer(x))  # collect and mix, then think
        return self.last(x)


def train(who, side, known, rounds, seed):
    torch.manual_seed(seed)
    model = GNN(len(who), rounds)
    learn = torch.optim.Adam(model.parameters(), 0.01)
    for _ in range(150):
        loss = nn.functional.cross_entropy(model(who)[known], side[known])
        learn.zero_grad()
        loss.backward()
        learn.step()
    with torch.no_grad():
        return model(who).argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--known", type=int, nargs="+", default=[0, 33], help="members whose side is given")
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2, 3, 6])
    parser.add_argument("--runs", type=int, default=20, help="average over this many runs")
    args = parser.parse_args()

    club = nx.karate_club_graph()
    links = torch.tensor(nx.to_numpy_array(club, weight=None), dtype=torch.float32)
    side = torch.tensor([club.nodes[i]["club"] == "Officer" for i in club]).long()
    if not all(0 <= i < len(side) for i in args.known) or len(set(side[args.known].tolist())) < 2:
        parser.error("--known needs members from 0 to 33, with at least one from each side")
    if min(args.rounds) < 1 or args.runs < 1:
        parser.error("--rounds and --runs must be 1 or more")

    hidden = [i for i in range(len(side)) if i not in args.known]
    print(f"Known: {', '.join(map(str, args.known))}. "
          f"To find: {len(hidden)} members")
    print("rounds  without links  with links")
    wrong = torch.zeros(len(side))
    for rounds in args.rounds:
        score = []
        for matrix in (links * 0, links):
            right = [train(average(matrix), side, args.known, rounds, s) == side for s in range(args.runs)]
            score.append(torch.stack(right).float()[:, hidden].mean().item())
        wrong += 1 - torch.stack(right).float().mean(0)
        print(f"{rounds:6}{score[0]:15.0%}{score[1]:12.0%}")

    print("\nHardest members:")
    for i in wrong.argsort(descending=True)[:3].tolist():
        if wrong[i] > 0 and i in hidden:
            friends = list(club[i])
            same = sum(side[f].item() == side[i].item() for f in friends)
            print(f"  {i}: wrong in {wrong[i] / len(args.rounds):.0%} of the runs, "
                  f"{same} of {len(friends)} friends went the same way")


if __name__ == "__main__":
    main()
