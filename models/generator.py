import torch
import torch.nn as nn

class Generator(nn.Module):

    def __init__(self, noise_dim=32, hidden_dim=64, seq_len=50, features=5):
        super().__init__()

        self.seq_len = seq_len

        self.fc = nn.Linear(noise_dim, hidden_dim)

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True
        )

        self.output = nn.Linear(hidden_dim, features)

    def forward(self, z):

        x = self.fc(z)

        # expand to sequence
        x = x.unsqueeze(1).repeat(1, self.seq_len, 1)

        x, _ = self.lstm(x)

        out = self.output(x)

        return out