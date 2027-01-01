# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.6", "scikit-learn>=1.5"]
# ///
"""Train a first neural network in PyTorch: read small handwritten digits."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DigitReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(64, 32),  # 64 pixels in, 32 numbers out
            nn.ReLU(),
            nn.Linear(32, 10),  # one score for each digit
        )

    def forward(self, x):
        return self.layers(x)


def load_data():
    digits = load_digits()
    x = torch.tensor(digits.data, dtype=torch.float32) / 16  # pixels from 0 to 1
    y = torch.tensor(digits.target)
    return train_test_split(x, y, test_size=0.2, random_state=0, stratify=y)


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    for x, y in loader:
        scores = model(x)          # 1. guess
        loss = loss_fn(scores, y)  # 2. how wrong?
        optimizer.zero_grad()      # 3. forget the old slopes
        loss.backward()            # 4. which way is better?
        optimizer.step()           # 5. change the weights a little


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


def main():
    torch.manual_seed(0)
    x_train, x_test, y_train, y_test = load_data()
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
    model = DigitReader()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    print(f"before: {accuracy(model, x_test, y_test):.1%} right")
    for epoch in range(1, 21):
        train_one_epoch(model, loader, loss_fn, optimizer)
        if epoch in (1, 2, 5, 10, 20):
            print(f"round {epoch}: {accuracy(model, x_test, y_test):.1%} right")

    torch.save(model.state_dict(), "digits.pt")
    again = DigitReader()
    again.load_state_dict(torch.load("digits.pt", weights_only=True))
    print(f"loaded from file: {accuracy(again, x_test, y_test):.1%} right")


if __name__ == "__main__":
    main()
