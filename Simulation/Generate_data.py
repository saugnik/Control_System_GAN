import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1")

episodes = 2000
max_steps = 500

data = []

for ep in range(episodes):

    state, _ = env.reset()

    for t in range(max_steps):

        action = env.action_space.sample()

        next_state, reward, terminated, truncated, _ = env.step(action)

        x, x_dot, theta, theta_dot = state
        u = action

        data.append([x, x_dot, theta, theta_dot, u])

        state = next_state

        if terminated or truncated:
            break

data = np.array(data)

np.save("../dataset/normal_data.npy", data)
print("Dataset saved:", data.shape)