"""
One-class detection baselines (Section 2.4, Table 3).

These separate the contribution of reconstruction scoring from the contribution
of the adversarial component: if the LSTM autoencoder matches the GAN, the
adversarial machinery is not earning its place.

Every baseline is fit on the healthy training split only and exposes
`score(windows) -> higher means more anomalous`.
"""

import numpy as np
import torch
import torch.nn as nn

from experiments import config as cfg


def _flatten(windows):
    return windows.reshape(len(windows), -1)


# ─── Classical baselines ─────────────────────────────────────────────────────
class PCABaseline:
    name = "pca"

    def __init__(self, n_components=16):
        self.n_components = n_components

    def fit(self, windows):
        from sklearn.decomposition import PCA
        self.model = PCA(n_components=self.n_components).fit(_flatten(windows))
        return self

    def score(self, windows):
        flat = _flatten(windows)
        recon = self.model.inverse_transform(self.model.transform(flat))
        return ((flat - recon) ** 2).mean(axis=1)


class IsolationForestBaseline:
    name = "ifor"

    def fit(self, windows):
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(n_estimators=200, random_state=0).fit(_flatten(windows))
        return self

    def score(self, windows):
        return -self.model.score_samples(_flatten(windows))


class OneClassSVMBaseline:
    name = "ocsvm"

    def __init__(self, max_fit=4000):
        self.max_fit = max_fit   # OCSVM is O(n^2); subsample to keep it tractable

    def fit(self, windows):
        from sklearn.svm import OneClassSVM

        flat = _flatten(windows)
        if len(flat) > self.max_fit:
            idx = np.random.default_rng(0).choice(len(flat), self.max_fit, replace=False)
            flat = flat[idx]
        self.model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(flat)
        return self

    def score(self, windows):
        return -self.model.score_samples(_flatten(windows))


# ─── Neural baselines ────────────────────────────────────────────────────────
class _LSTMAutoencoder(nn.Module):
    def __init__(self, features=cfg.N_FEATURES, hidden=cfg.HIDDEN_DIM,
                 layers=cfg.LSTM_LAYERS, seq_len=cfg.SEQ_LEN):
        super().__init__()
        self.seq_len = seq_len
        self.encoder = nn.LSTM(features, hidden, layers, batch_first=True)
        self.decoder = nn.LSTM(hidden, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, features)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        latent = h[-1].unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.decoder(latent)
        return self.head(out)


class _LSTMPredictor(nn.Module):
    def __init__(self, features=cfg.N_FEATURES, hidden=cfg.HIDDEN_DIM,
                 layers=cfg.LSTM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(features, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, features)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out)


class _TorchBaseline:
    """Shared fit/score loop for the two recurrent baselines."""

    def __init__(self, device="cpu", epochs=cfg.EPOCHS, seed=0):
        self.device = device
        self.epochs = epochs
        self.seed = seed

    def _targets(self, batch):
        raise NotImplementedError

    def _inputs(self, batch):
        return batch

    def fit(self, windows):
        torch.manual_seed(self.seed)
        self.model = self._build().to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        data = torch.as_tensor(windows, dtype=torch.float32)
        for _ in range(self.epochs):
            perm = torch.randperm(len(data))
            for i in range(0, len(data), cfg.BATCH_SIZE):
                batch = data[perm[i:i + cfg.BATCH_SIZE]].to(self.device)
                opt.zero_grad()
                loss = ((self.model(self._inputs(batch)) - self._targets(batch)) ** 2).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.GRAD_CLIP)
                opt.step()
        return self

    def score(self, windows):
        self.model.eval()
        out = []
        data = torch.as_tensor(windows, dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, len(data), 256):
                batch = data[i:i + 256].to(self.device)
                err = (self.model(self._inputs(batch)) - self._targets(batch)) ** 2
                out.append(err.mean(dim=(1, 2)).cpu().numpy())
        return np.concatenate(out)


class LSTMAutoencoderBaseline(_TorchBaseline):
    name = "ae"

    def _build(self):
        return _LSTMAutoencoder()

    def _targets(self, batch):
        return batch


class LSTMPredictorBaseline(_TorchBaseline):
    name = "pred"

    def _build(self):
        return _LSTMPredictor()

    def _inputs(self, batch):
        return batch[:, :-1, :]

    def _targets(self, batch):
        return batch[:, 1:, :]


ALL_BASELINES = [
    PCABaseline,
    IsolationForestBaseline,
    OneClassSVMBaseline,
    LSTMAutoencoderBaseline,
    LSTMPredictorBaseline,
]
