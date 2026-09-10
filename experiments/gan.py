"""
Adversarial training on healthy closed-loop windows (Section 3.4).

Losses are logged per iteration, not per epoch: the per-epoch average smooths
away the min-max oscillation that Figure 6 is meant to show.
"""

import time

import numpy as np
import torch
import torch.nn as nn

from experiments import config as cfg
from models.generator import Generator
from models.discriminator import Discriminator


def build_models(device="cpu", seed=0):
    torch.manual_seed(seed)
    G = Generator(noise_dim=cfg.NOISE_DIM, hidden_dim=cfg.HIDDEN_DIM,
                  seq_len=cfg.SEQ_LEN, features=cfg.N_FEATURES).to(device)
    D = Discriminator(features=cfg.N_FEATURES, hidden_dim=cfg.HIDDEN_DIM).to(device)
    return G, D


def train(windows, device="cpu", epochs=cfg.EPOCHS, seed=0, verbose=True):
    """Train the GAN on normalised healthy windows.

    Returns (G, D, history) where history holds per-iteration losses and the
    measured wall-clock training time.
    """
    G, D = build_models(device, seed)

    opt_G = torch.optim.Adam(G.parameters(), lr=cfg.LR, betas=cfg.BETAS)
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg.LR, betas=cfg.BETAS)
    criterion = nn.BCELoss()

    data = torch.as_tensor(windows, dtype=torch.float32)
    history = {"d_loss": [], "g_loss": [], "d_real": [], "d_fake": []}

    torch.manual_seed(seed)
    start = time.time()

    for epoch in range(epochs):
        perm = torch.randperm(len(data))

        for i in range(0, len(data), cfg.BATCH_SIZE):
            real = data[perm[i:i + cfg.BATCH_SIZE]].to(device)
            n = real.size(0)

            real_labels = torch.ones(n, 1, device=device)
            fake_labels = torch.zeros(n, 1, device=device)

            # ── Discriminator ──
            opt_D.zero_grad()
            z = torch.randn(n, cfg.NOISE_DIM, device=device)
            fake = G(z)

            d_real = D(real)
            d_fake = D(fake.detach())
            d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)

            d_loss.backward()
            nn.utils.clip_grad_norm_(D.parameters(), cfg.GRAD_CLIP)
            opt_D.step()

            # ── Generator ──
            opt_G.zero_grad()
            z = torch.randn(n, cfg.NOISE_DIM, device=device)
            g_loss = criterion(D(G(z)), real_labels)

            g_loss.backward()
            nn.utils.clip_grad_norm_(G.parameters(), cfg.GRAD_CLIP)
            opt_G.step()

            history["d_loss"].append(d_loss.item())
            history["g_loss"].append(g_loss.item())
            history["d_real"].append(d_real.mean().item())
            history["d_fake"].append(d_fake.mean().item())

        if verbose:
            k = len(data) // cfg.BATCH_SIZE + 1
            print(f"  epoch {epoch + 1:>3}/{epochs} | "
                  f"D {np.mean(history['d_loss'][-k:]):.4f} | "
                  f"G {np.mean(history['g_loss'][-k:]):.4f} | "
                  f"{time.time() - start:.0f}s")

    history["train_time"] = time.time() - start
    G.eval()
    D.eval()
    return G, D, history
