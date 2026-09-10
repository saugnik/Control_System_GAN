"""
Physics-consistent trajectory correction (Section 3.6).

The latent search of eq. (10) is reused, but regularised by the composite
objective of eq. (12). The distinguishing term is the dynamic residual
L_phys (eq. 13), which penalises any window the plant could not have produced
under the recorded input -- a constraint smoothness alone does not impose.
"""

import numpy as np
import torch

from experiments import config as cfg
from experiments import plant
from experiments.detect import latent_search


class PhysicsResidual:
    """L_phys of eq. (13), evaluated on normalised generator output.

    The generator works in normalised coordinates, so windows are mapped back to
    physical units before the CartPole vector field is applied. The residual is
    then re-scaled by the per-channel training standard deviation so that no
    single state channel dominates purely through its physical magnitude.
    """

    def __init__(self, normaliser, device="cpu"):
        self.mean = torch.as_tensor(normaliser.mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(normaliser.std, dtype=torch.float32, device=device)

    def __call__(self, generated):
        physical = generated * self.std + self.mean       # (B, T, 5)
        states = physical[..., :4]
        forces = physical[..., 4]

        # First-order difference as the derivative estimate, per Section 3.6.
        deriv = (states[:, 1:, :] - states[:, :-1, :]) / cfg.TS
        predicted = plant.dynamics_torch(states[:, :-1, :], forces[:, :-1])

        residual = (deriv - predicted) / self.std[:4]
        return (residual ** 2).mean(dim=(1, 2))


def correct_windows(G, D, windows, normaliser, device="cpu", batch_size=128,
                    weights=None, use_physics=True, **kw):
    """Return corrected windows in *physical* units.

    windows : normalised array (B, T, C)
    """
    phys_fn = PhysicsResidual(normaliser, device) if use_physics else None
    w = weights or {
        "rec": cfg.LAMBDA_REC,
        "adv": cfg.LAMBDA_ADV,
        "smooth": cfg.LAMBDA_SMOOTH,
        "phys": cfg.LAMBDA_PHYS if use_physics else 0.0,
    }

    out = []
    for i in range(0, len(windows), batch_size):
        batch = torch.as_tensor(windows[i:i + batch_size], dtype=torch.float32)
        _, gen = latent_search(G, batch, D=D, weights=w, phys_fn=phys_fn,
                               device=device, **kw)
        out.append(gen.numpy())

    corrected = np.concatenate(out) if out else np.empty((0,) + windows.shape[1:])
    return normaliser.inverse(corrected)


# ─── Correction metrics (eqs. 17-18) ─────────────────────────────────────────
def correction_metrics(healthy, faulty, corrected):
    """RMSE, MAE, NRMSE and the correction improvement I_C.

    All three arrays are in physical units, shape (B, T, C).
    """
    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    e_fault = rmse(healthy, faulty)
    e_corr = rmse(healthy, corrected)
    span = healthy.max() - healthy.min()

    return {
        "rmse_faulty": e_fault,
        "rmse_corrected": e_corr,
        "mae": float(np.mean(np.abs(healthy - corrected))),
        "nrmse": e_corr / span if span else float("nan"),
        "improvement": (e_fault - e_corr) / e_fault * 100.0 if e_fault else 0.0,
    }


def smoothness(windows):
    """Mean squared first difference, reported in the ablation."""
    diffs = np.diff(windows, axis=1)
    return float(np.mean(diffs ** 2))


def physics_residual_numpy(windows):
    """L_phys in physical units, for reporting rather than optimisation."""
    states = windows[..., :4]
    forces = windows[..., 4]

    deriv = (states[:, 1:, :] - states[:, :-1, :]) / cfg.TS
    predicted = np.stack([
        np.stack([plant.dynamics(states[b, t], forces[b, t])
                  for t in range(states.shape[1] - 1)])
        for b in range(states.shape[0])
    ])
    return float(np.mean((deriv - predicted) ** 2))
