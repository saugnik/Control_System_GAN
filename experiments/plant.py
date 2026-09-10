"""
Continuous-force CartPole plant and LQR design.

The gymnasium CartPole-v1 environment exposes only a discrete action in {0, 1},
which is incompatible with the LQR law u = -K(x - x_d) and with the physics
residual of eq. (13): both need a continuous force. The equations of motion are
therefore integrated here directly, with the parameters of Table 1.

Provides both a NumPy path (simulation) and a differentiable torch path (the
physics term of the correction objective).
"""

import numpy as np

from experiments import config as cfg


# ─── Continuous dynamics ─────────────────────────────────────────────────────
def dynamics(state, force):
    """xdot = f(x, u) for the CartPole, with u a continuous force in newtons.

    state : array_like, shape (4,)  -> [x, x_dot, theta, theta_dot]
    force : float                   -> applied horizontal force on the cart
    """
    x_dot = state[1]
    theta = state[2]
    theta_dot = state[3]

    total_mass = cfg.M_CART + cfg.M_POLE
    pole_mass_length = cfg.M_POLE * cfg.L_POLE

    sin_t = np.sin(theta)
    cos_t = np.cos(theta)

    temp = (force + pole_mass_length * theta_dot**2 * sin_t) / total_mass
    theta_acc = (cfg.GRAVITY * sin_t - cos_t * temp) / (
        cfg.L_POLE * (4.0 / 3.0 - cfg.M_POLE * cos_t**2 / total_mass)
    )
    x_acc = temp - pole_mass_length * theta_acc * cos_t / total_mass

    return np.array([x_dot, x_acc, theta_dot, theta_acc])


def rk4_step(state, force, dt=cfg.TS):
    """One fixed-step RK4 integration of `dynamics`."""
    k1 = dynamics(state, force)
    k2 = dynamics(state + 0.5 * dt * k1, force)
    k3 = dynamics(state + 0.5 * dt * k2, force)
    k4 = dynamics(state + dt * k3, force)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# ─── Linearisation about the upright equilibrium ─────────────────────────────
def linearise():
    """Return (A, B) of the linearisation of `dynamics` about theta = 0, u = 0."""
    total_mass = cfg.M_CART + cfg.M_POLE
    denom = cfg.L_POLE * (4.0 / 3.0 - cfg.M_POLE / total_mass)

    # theta_acc ~= (g/denom) theta - (1/(total_mass*denom)) F
    dtheta_dtheta = cfg.GRAVITY / denom
    dtheta_dF = -1.0 / (total_mass * denom)

    # x_acc = F/total_mass - (m*l/total_mass) * theta_acc
    ml_over_m = cfg.M_POLE * cfg.L_POLE / total_mass
    dx_dtheta = -ml_over_m * dtheta_dtheta
    dx_dF = 1.0 / total_mass - ml_over_m * dtheta_dF

    A = np.array([
        [0.0, 1.0, 0.0,        0.0],
        [0.0, 0.0, dx_dtheta,  0.0],
        [0.0, 0.0, 0.0,        1.0],
        [0.0, 0.0, dtheta_dtheta, 0.0],
    ])
    B = np.array([[0.0], [dx_dF], [0.0], [dtheta_dF]])
    return A, B


def lqr_gain(Q=None, R=None):
    """LQR gain K for the linearised plant, solving the continuous ARE."""
    from scipy.linalg import solve_continuous_are

    A, B = linearise()
    Q = np.diag(cfg.Q_LQR if Q is None else Q)
    R = np.array([[cfg.R_LQR if R is None else R]])

    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K.flatten()


def saturate(force):
    """Actuator limit of Table 1."""
    return float(np.clip(force, -cfg.FORCE_MAX, cfg.FORCE_MAX))


# ─── Differentiable dynamics for the physics residual ────────────────────────
def dynamics_torch(states, forces):
    """Batched, autograd-friendly f(x, u).

    states : tensor (..., 4) in physical units
    forces : tensor (...,)   in newtons
    returns  tensor (..., 4)
    """
    import torch

    x_dot = states[..., 1]
    theta = states[..., 2]
    theta_dot = states[..., 3]

    total_mass = cfg.M_CART + cfg.M_POLE
    pole_mass_length = cfg.M_POLE * cfg.L_POLE

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)

    temp = (forces + pole_mass_length * theta_dot**2 * sin_t) / total_mass
    theta_acc = (cfg.GRAVITY * sin_t - cos_t * temp) / (
        cfg.L_POLE * (4.0 / 3.0 - cfg.M_POLE * cos_t**2 / total_mass)
    )
    x_acc = temp - pole_mass_length * theta_acc * cos_t / total_mass

    return torch.stack([x_dot, x_acc, theta_dot, theta_acc], dim=-1)
