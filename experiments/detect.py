"""
Anomaly scoring and threshold selection (Section 3.5).

The primary detector is the AnoGAN-style reconstruction residual of eq. (10);
the discriminator score 1 - D(x) is retained as a baseline. The latent search is
batched over windows and restarts so that scoring a test split is one
optimisation rather than thousands.
"""

import numpy as np
import torch

from experiments import config as cfg


# ─── Latent search ───────────────────────────────────────────────────────────
def latent_search(G, x, D=None, steps=cfg.LATENT_STEPS, restarts=cfg.LATENT_RESTARTS,
                  lr=cfg.LATENT_LR, tol=cfg.LATENT_TOL, weights=None, phys_fn=None,
                  device="cpu", seed=None):
    """Solve z* = argmin_z L(z) for a batch of windows.

    x       : tensor (B, T, C), normalised
    weights : dict with keys rec/adv/smooth/phys. Reconstruction only if None,
              which is the scoring objective of eq. (10).
    phys_fn : callable(generated) -> per-sample physics residual (B,), or None.

    Returns (best_residual (B,), best_reconstruction (B, T, C)).
    """
    if seed is not None:
        torch.manual_seed(seed)

    w = {"rec": 1.0, "adv": 0.0, "smooth": 0.0, "phys": 0.0}
    if weights:
        w.update(weights)

    B = x.shape[0]
    x_rep = x.repeat(restarts, 1, 1).to(device)          # (R*B, T, C)

    z = torch.randn(restarts * B, cfg.NOISE_DIM, device=device, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)

    # The LSTM has no dropout or batch-norm, so train mode changes nothing
    # numerically; it is required for the cuDNN backward pass through the LSTM.
    was_training = G.training
    G.train()

    prev = None
    for step in range(steps):
        opt.zero_grad()
        gen = G(z)

        rec = ((gen - x_rep) ** 2).mean(dim=(1, 2))          # (R*B,)
        total = w["rec"] * rec

        if w["adv"] and D is not None:
            total = total + w["adv"] * (1.0 - D(gen).squeeze(-1))
        if w["smooth"]:
            diffs = gen[:, 1:, :] - gen[:, :-1, :]
            total = total + w["smooth"] * (diffs ** 2).mean(dim=(1, 2))
        if w["phys"] and phys_fn is not None:
            total = total + w["phys"] * phys_fn(gen)

        loss = total.sum()
        loss.backward()
        opt.step()

        cur = loss.item()
        if prev is not None and abs(prev - cur) <= tol * max(abs(prev), 1e-12):
            break
        prev = cur

    if not was_training:
        G.eval()

    with torch.no_grad():
        gen = G(z)
        # Score is always the reconstruction residual, whatever drove the search.
        residual = ((gen - x_rep) ** 2).mean(dim=(1, 2))
        residual = residual.view(restarts, B)
        gen = gen.view(restarts, B, *gen.shape[1:])

        best_idx = residual.argmin(dim=0)                    # (B,)
        best_res = residual[best_idx, torch.arange(B, device=device)]
        best_gen = gen[best_idx, torch.arange(B, device=device)]

    return best_res.cpu().numpy(), best_gen.cpu()


# ─── Scores ──────────────────────────────────────────────────────────────────
def reconstruction_scores(G, windows, device="cpu", batch_size=256, **kw):
    """a_R(x) of eq. (10), computed in batches."""
    out = []
    for i in range(0, len(windows), batch_size):
        batch = torch.as_tensor(windows[i:i + batch_size], dtype=torch.float32)
        res, _ = latent_search(G, batch, device=device, **kw)
        out.append(res)
    return np.concatenate(out) if out else np.array([])


def discriminator_scores(D, windows, device="cpu", batch_size=512):
    """a_D(x) = 1 - D(x), the baseline of Section 3.5."""
    D.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = torch.as_tensor(windows[i:i + batch_size],
                                    dtype=torch.float32).to(device)
            out.append((1.0 - D(batch).squeeze(-1)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


# ─── Threshold and metrics ───────────────────────────────────────────────────
def youden_threshold(labels, scores):
    """tau* maximising TPR - FPR (eq. 11), computed on the validation split."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores)
    return float(thresholds[np.argmax(tpr - fpr)])


def classification_metrics(labels, scores, threshold):
    """Metrics at a frozen threshold, plus the threshold-free AUC."""
    from sklearn.metrics import roc_auc_score, confusion_matrix

    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "auc": float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else float("nan"),
        "accuracy": (tp + tn) / len(labels) * 100.0,
        "precision": precision * 100.0,
        "recall": recall * 100.0,
        "f1": f1 * 100.0,
        "far": fp / (fp + tn) * 100.0 if (fp + tn) else 0.0,
    }
