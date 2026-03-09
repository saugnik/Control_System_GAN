"""
Generate faulty control system data with various fault types.

Fault Types:
  1. Sensor noise  — Gaussian noise injected into observations
  2. Stuck actuator — action freezes to a constant value
  3. Drift          — gradual bias added to sensor readings over time

Outputs:
  - dataset/fault_data.npy         — faulty trajectories (N x 5)
  - dataset/true_labels.npy        — ground truth: 0 = normal, 1 = faulty
  - dataset/predicted_labels.npy   — placeholder predictions for evaluation
"""

import gymnasium as gym
import numpy as np
import os

np.random.seed(42)

env = gym.make("CartPole-v1")

episodes = 500
max_steps = 500

normal_data = []
fault_data = []
true_labels = []  # 0 = normal, 1 = fault


# ─── Generate normal episodes ────────────────────────────────────────────────
for ep in range(episodes):
    state, _ = env.reset()
    for t in range(max_steps):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        x, x_dot, theta, theta_dot = state
        normal_data.append([x, x_dot, theta, theta_dot, float(action)])
        true_labels.append(0)
        state = next_state
        if terminated or truncated:
            break


# ─── Generate faulty episodes ────────────────────────────────────────────────
fault_types = ["sensor_noise", "stuck_actuator", "drift"]

for ep in range(episodes):
    state, _ = env.reset()
    fault = np.random.choice(fault_types)
    stuck_action = np.random.randint(0, 2)

    for t in range(max_steps):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        x, x_dot, theta, theta_dot = state

        if fault == "sensor_noise":
            # inject Gaussian noise into all sensor readings
            noise = np.random.normal(0, 0.5, size=4)
            x += noise[0]
            x_dot += noise[1]
            theta += noise[2]
            theta_dot += noise[3]

        elif fault == "stuck_actuator":
            # actuator is stuck at a fixed value
            action = stuck_action

        elif fault == "drift":
            # gradual bias accumulates over time
            drift = 0.01 * t
            x += drift
            theta += drift * 0.5

        fault_data.append([x, x_dot, theta, theta_dot, float(action)])
        true_labels.append(1)
        state = next_state
        if terminated or truncated:
            break


# ─── Save outputs ────────────────────────────────────────────────────────────
fault_data = np.array(fault_data)
normal_data = np.array(normal_data)
all_data = np.vstack([normal_data, fault_data])
true_labels = np.array(true_labels)

# generate simple predicted labels using a threshold on deviation from mean
normal_mean = normal_data.mean(axis=0)
normal_std = normal_data.std(axis=0) + 1e-8
z_scores = np.abs((all_data - normal_mean) / normal_std)
anomaly_score = z_scores.mean(axis=1)
predicted_labels = (anomaly_score > 1.5).astype(int)

os.makedirs("../dataset", exist_ok=True)
np.save("../dataset/fault_data.npy", fault_data)
np.save("../dataset/true_labels.npy", true_labels)
np.save("../dataset/predicted_labels.npy", predicted_labels)

print(f"Normal data shape:  {normal_data.shape}")
print(f"Fault data shape:   {fault_data.shape}")
print(f"True labels shape:  {true_labels.shape}")
print(f"Predicted labels:   {predicted_labels.shape}")
print(f"  Normal: {(true_labels == 0).sum()}, Faulty: {(true_labels == 1).sum()}")
print(f"  Predicted normal: {(predicted_labels == 0).sum()}, Predicted faulty: {(predicted_labels == 1).sum()}")
print("Saved to ../dataset/")
