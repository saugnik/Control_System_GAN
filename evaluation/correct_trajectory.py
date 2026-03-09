"""
Corrected Trajectory Estimation using the trained Generator.

Given a faulty control trajectory, this script finds the closest latent
vector z* via gradient-based optimization such that G(z*) approximates
a "corrected" healthy version of the trajectory.

Process:
  1. Load a faulty trajectory from fault_data.npy
  2. Optimise z in latent space to minimise ||G(z) - faulty||^2
  3. The result G(z*) is the corrected (healthy) trajectory estimate
  4. Plot faulty vs corrected trajectories side-by-side
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# resolve paths relative to this script's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")
sys.path.append(PROJECT_ROOT)

from models.generator import Generator
from models.discriminator import Discriminator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Load generator ──────────────────────────────────────────────────────────
G = Generator().to(device)
G.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "saved_models/generator_model.pth"), map_location=device, weights_only=True))
G.eval()

# ─── Load discriminator ──────────────────────────────────────────────────────
D = Discriminator().to(device)
D.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "saved_models/discriminator_model.pth"), map_location=device, weights_only=True))
D.eval()

# ─── Load a faulty trajectory ────────────────────────────────────────────────
fault_data = np.load(os.path.join(PROJECT_ROOT, "dataset/fault_data.npy"))

SEQ_LEN = 50
# take first complete sequence as the faulty input
faulty_seq = fault_data[:SEQ_LEN]
faulty_tensor = torch.tensor(faulty_seq, dtype=torch.float32).unsqueeze(0).to(device)

# ─── Optimise latent vector z ────────────────────────────────────────────────
NOISE_DIM = 32
NUM_STEPS = 1000
LR = 0.01

# initialise z as a learnable parameter
z = torch.randn(1, NOISE_DIM, device=device, requires_grad=True)
optimizer = torch.optim.Adam([z], lr=LR)

print("Optimising latent vector to find corrected trajectory...")

# CRITICAL FIX: To optimize 'z', gradients must pass through the Generator's LSTM. 
# PyTorch/cuDNN requires the LSTM to be in train mode to compute these backward gradients.
G.train()

for step in range(NUM_STEPS):
    optimizer.zero_grad()
    generated = G(z)
    
    # 1. MSE Loss (keep it close-ish to the original trajectory)
    mse_loss = torch.nn.functional.mse_loss(generated, faulty_tensor)
    
    # 2. Discriminator Loss (make it look like a healthy trajectory)
    # We want to maximize D(generated), so we minimize 1 - D(generated)
    d_score = D(generated)
    d_loss = 1.0 - d_score.mean()
    
    # 3. Smoothness Penalty (reduce high-frequency jitter)
    diffs = generated[:, 1:, :] - generated[:, :-1, :]
    smoothness_loss = torch.mean(diffs ** 2)
    
    # Combined Loss (weights can be tuned)
    loss = 1.0 * mse_loss + 0.1 * d_loss + 5.0 * smoothness_loss
    
    loss.backward()
    optimizer.step()

    if (step + 1) % 200 == 0:
        print(f"  Step {step+1}/{NUM_STEPS} | Total Loss: {loss.item():.4f} | MSE: {mse_loss.item():.4f} | D_loss: {d_loss.item():.4f} | Smooth: {smoothness_loss.item():.4f}")

# Revert generator back to eval mode for final inference
G.eval()

# ─── Get corrected trajectory ────────────────────────────────────────────────
with torch.no_grad():
    corrected = G(z).cpu().numpy()[0]

faulty_np = faulty_seq

# ─── Visualise results ───────────────────────────────────────────────────────
labels = ["x (position)", "x_dot (velocity)", "θ (pole angle)",
          "θ_dot (angular vel)", "u (control input)"]

fig, axes = plt.subplots(3, 2, figsize=(12, 10))
fig.suptitle("Faulty vs Corrected Trajectory", fontsize=14, fontweight="bold")

for i, ax in enumerate(axes.flat):
    if i < 5:
        ax.plot(faulty_np[:, i], label="Faulty", color="red", alpha=0.7, linewidth=1.5)
        ax.plot(corrected[:, i], label="Corrected", color="green", alpha=0.7, linewidth=1.5)
        ax.set_title(labels[i])
        ax.set_xlabel("Time step")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.axis("off")

plt.tight_layout()
out_path = os.path.join(SCRIPT_DIR, "corrected_trajectory.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Plot saved to {out_path}")
plt.show()
