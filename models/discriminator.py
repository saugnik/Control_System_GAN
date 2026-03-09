import torch
import torch.nn as nn

class Discriminator(nn.Module):

    def __init__(self, features=5, hidden_dim=64):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, 1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        _, (hidden, _) = self.lstm(x)

        out = self.fc(hidden[-1])

        out = self.sigmoid(out)

        return out