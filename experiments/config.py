"""
Single source of truth for every experimental constant in the paper.

Any number that appears in a table of the manuscript is defined here or is
measured by the pipeline; nothing is hard-coded at a call site.
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

for _d in (DATA_DIR, MODEL_DIR, FIG_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ─── Plant (Table 1) ─────────────────────────────────────────────────────────
M_CART = 1.0        # kg
M_POLE = 0.1        # kg
L_POLE = 0.5        # m, half-length
GRAVITY = 9.8       # m/s^2
FORCE_MAX = 10.0    # N
TS = 0.02           # s, sampling period

# ─── Controller ──────────────────────────────────────────────────────────────
# LQR weights on [x, x_dot, theta, theta_dot] and on the input.
Q_LQR = (1.0, 1.0, 10.0, 1.0)
R_LQR = 0.1
REFERENCE = (0.0, 0.0, 0.0, 0.0)   # regulate to upright at the origin

# ─── Data collection ─────────────────────────────────────────────────────────
N_EPISODES = 1000
EPISODE_LEN = 300           # steps -> 6.0 s per episode
INIT_STATE_SPREAD = (0.20, 0.15, 0.10, 0.15)   # uniform +/- on each channel
PROCESS_NOISE_STD = 0.002   # excitation, keeps episodes from collapsing to one curve
SENSOR_NOISE_STD = 0.001    # nominal healthy measurement noise

# Episode-level split. Windows are only ever formed inside a split.
SPLIT = (0.70, 0.15, 0.15)  # train / val / test

# ─── Windowing ───────────────────────────────────────────────────────────────
SEQ_LEN = 50
STRIDE = 10                 # >1 so consecutive windows are not near-duplicates
N_FEATURES = 5

# ─── GAN (Table 2) ───────────────────────────────────────────────────────────
NOISE_DIM = 32
HIDDEN_DIM = 64
LSTM_LAYERS = 2
BATCH_SIZE = 64
EPOCHS = 30
LR = 2e-4
BETAS = (0.5, 0.999)
GRAD_CLIP = 5.0
ACT_G = "tanh (LSTM), linear head"
ACT_D = "tanh (LSTM), sigmoid head"
WEIGHT_INIT = "PyTorch default (Xavier-uniform LSTM, Kaiming-uniform linear)"

# ─── Latent search ───────────────────────────────────────────────────────────
LATENT_STEPS = 300
LATENT_RESTARTS = 2
LATENT_LR = 0.05
LATENT_TOL = 1e-6           # relative improvement stopping tolerance
LATENT_INIT = "z ~ N(0, I)"

# ─── Correction objective weights (eq. 12) ───────────────────────────────────
LAMBDA_REC = 1.0
LAMBDA_ADV = 0.1
LAMBDA_SMOOTH = 5.0
LAMBDA_PHYS = 1.0

# ─── Faults ──────────────────────────────────────────────────────────────────
# Severity is dimensionless: a multiple of the healthy channel standard
# deviation measured on the training split. See the module docstring of
# experiments/faults.py for why absolute magnitudes do not transfer to the
# closed-loop plant.
NOMINAL_SIGMA = 1.0         # sensor noise std, in channel-std units
NOMINAL_ALPHA = 1.0         # drift offset after DRIFT_HORIZON steps, in std units
NOMINAL_STUCK = 1.0         # stuck actuator value, in input-std units
DRIFT_CHANNELS = (0, 2)     # cart position and pole angle

# Statistics of the healthy closed-loop plant are only known after collection;
# this fallback keeps the fault classes constructible before then.
FALLBACK_SCALE = (0.086, 0.071, 0.011, 0.042, 0.271)

SEVERITY_SWEEP = {
    "sensor_noise":   [0.125, 0.25, 0.5, 1.0, 2.0],
    "sensor_drift":   [0.25, 0.5, 1.0, 2.0],
    "stuck_actuator": [0.0, 0.5, 1.0, 2.0],
}

KNOWN_FAULTS = ["sensor_noise", "sensor_drift", "stuck_actuator"]
UNSEEN_FAULTS = [
    "actuator_bias",
    "sensor_dropout",
    "sensor_scaling",
    "abrupt_sensor_bias",
    "partial_actuator_loss",
    "compound_drift_noise",
    "compound_sensor_actuator",
]

# ─── Runs ────────────────────────────────────────────────────────────────────
SEEDS = [0, 1, 2, 3, 4]

# The latent search is an inference-time optimisation, so evaluation sets are
# capped. Sweeps and the ablation run on the first seed only; the headline
# detection table runs on every seed and is reported as mean +/- std.
MAX_EVAL_WINDOWS = 600      # per class, for the main detection table
MAX_SWEEP_WINDOWS = 250     # per class, for severity / unseen-fault sweeps
MAX_CORRECT_WINDOWS = 120   # correction is the most expensive path
N_CLOSEDLOOP_SEEDS = 5

# ─── Closed-loop evaluation ──────────────────────────────────────────────────
CL_STEP_REF = 0.5           # m, step in cart position
CL_DURATION = 600           # steps -> 12 s
CL_SETTLE_BAND = 0.02       # +/- 2 % of the step for settling time
