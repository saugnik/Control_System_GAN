"""
Closed-loop data collection, episode-level splitting, windowing and
normalisation (Sections 3.3-3.4 and 4.1).

Healthy data are collected under the stabilizing controller of eq. (5), so the
learned normality is that of the closed-loop plant.

Every episode is simulated from a per-episode seed that fixes the initial state
and both noise sequences. Re-simulating the same episode with a fault attached
therefore differs from the healthy run *only* by the fault, which is what makes
the ground-truth comparison of Section 4.7 meaningful.
"""

import numpy as np

from experiments import config as cfg
from experiments import plant
from experiments.faults import make_fault


# ─── Simulation ──────────────────────────────────────────────────────────────
def simulate_episode(seed, K, fault_name="healthy", t_f=None, severity=None,
                     n_steps=None, reference=None, scale=None):
    """Simulate one closed-loop episode.

    Returns a dict with
      record     : (n_steps, 5) what the monitor sees -> [measured x, u applied]
      true_state : (n_steps, 4) the actual plant state
      t_f        : fault initiation step (n_steps if healthy)
      diverged   : True if the pole fell past the linearisation's validity
    """
    n_steps = n_steps or cfg.EPISODE_LEN
    reference = np.asarray(reference if reference is not None else cfg.REFERENCE,
                           dtype=float)

    rng = np.random.default_rng(seed)

    spread = np.asarray(cfg.INIT_STATE_SPREAD)
    state = rng.uniform(-spread, spread)

    # Pre-draw noise so the healthy and faulty runs of the same seed share it.
    proc_noise = rng.normal(0.0, cfg.PROCESS_NOISE_STD, size=(n_steps, 4))
    sens_noise = rng.normal(0.0, cfg.SENSOR_NOISE_STD, size=(n_steps, 4))

    if t_f is None:
        t_f = rng.integers(n_steps // 5, n_steps // 2) if fault_name != "healthy" else n_steps
    fault = make_fault(fault_name, t_f, np.random.default_rng(seed + 10_000),
                       severity, scale)

    record = np.zeros((n_steps, 5))
    true_state = np.zeros((n_steps, 4))
    diverged = False

    for t in range(n_steps):
        measured = state + sens_noise[t]
        measured = fault.corrupt_sensor(measured, t)

        u_cmd = plant.saturate(float(-K @ (measured - reference)))
        u_applied = plant.saturate(fault.corrupt_actuator(u_cmd, t))

        record[t] = [*measured, u_applied]
        true_state[t] = state

        state = plant.rk4_step(state, u_applied) + proc_noise[t]

        if abs(state[2]) > 0.6 or abs(state[0]) > 5.0:
            diverged = True
            record[t + 1:] = record[t]
            true_state[t + 1:] = true_state[t]
            break

    return {"record": record, "true_state": true_state,
            "t_f": int(t_f), "diverged": diverged}


def collect_healthy(K, n_episodes=None, seed_offset=0):
    """Collect healthy closed-loop episodes as a list of (n_steps, 5) arrays."""
    n_episodes = n_episodes or cfg.N_EPISODES
    episodes = []
    for i in range(n_episodes):
        ep = simulate_episode(seed_offset + i, K, "healthy")
        episodes.append(ep["record"])
    return episodes


# ─── Episode-level split ─────────────────────────────────────────────────────
def split_episodes(episodes, seed=0):
    """Partition episode *indices* before any windowing (Section 4.1).

    A random window-level split would place windows overlapping by SEQ_LEN-1
    samples on both sides of the split and inflate test performance.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(episodes))

    n_train = int(cfg.SPLIT[0] * len(episodes))
    n_val = int(cfg.SPLIT[1] * len(episodes))

    return {
        "train": [episodes[i] for i in idx[:n_train]],
        "val": [episodes[i] for i in idx[n_train:n_train + n_val]],
        "test": [episodes[i] for i in idx[n_train + n_val:]],
    }


# ─── Windowing ───────────────────────────────────────────────────────────────
def make_windows(episodes, seq_len=cfg.SEQ_LEN, stride=cfg.STRIDE):
    """Sliding windows formed strictly inside each episode."""
    windows = []
    for ep in episodes:
        for start in range(0, len(ep) - seq_len + 1, stride):
            windows.append(ep[start:start + seq_len])
    if not windows:
        return np.empty((0, seq_len, cfg.N_FEATURES))
    return np.stack(windows)


# ─── Normalisation (eq. 7) ───────────────────────────────────────────────────
class Normaliser:
    """Channel-wise standardisation with statistics from the training split only."""

    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit(self, windows):
        flat = windows.reshape(-1, windows.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = flat.std(axis=0) + 1e-8
        return self

    def transform(self, windows):
        return (windows - self.mean) / self.std

    def inverse(self, windows):
        return windows * self.std + self.mean

    def state_dict(self):
        return {"mean": self.mean, "std": self.std}

    def load_state_dict(self, d):
        self.mean, self.std = d["mean"], d["std"]
        return self
