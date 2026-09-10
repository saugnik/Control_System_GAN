"""
Closed-loop evaluation with the monitor in the feedback path (Section 4.8).

This is what makes the correction claim testable in control terms rather than
only in RMSE: the corrected state is returned to the controller of eq. (5) and
the loop is scored on tracking error.

The latent search costs far more than one sampling period, so the monitor runs
every UPDATE_EVERY steps and the correction is held between updates. That is a
faithful description of what a prototype deployment can do at this cost; the
measured timings in Section 4.10 say whether the hold is necessary.
"""

import numpy as np
import torch

from experiments import config as cfg
from experiments import plant
from experiments.detect import latent_search
from experiments.correct import PhysicsResidual
from experiments.faults import make_fault

UPDATE_EVERY = 10


# ─── Model-based detector baseline ───────────────────────────────────────────
class ObserverDetector:
    """Luenberger-observer residual detector on the linearised plant.

    The conventional comparison point: a residual generator built from the
    analytical model rather than learned from data.
    """

    def __init__(self, K, pole_shift=-8.0):
        from scipy.signal import place_poles

        A, B = plant.linearise()
        C = np.eye(4)
        desired = np.array([pole_shift - 1, pole_shift - 2, pole_shift - 3, pole_shift - 4])
        self.L = place_poles(A.T, C.T, desired).gain_matrix.T
        self.A, self.B, self.C = A, B, C
        self.K = K
        self.reset()

    def reset(self):
        self.xhat = np.zeros(4)

    def step(self, y, u):
        residual = y - self.C @ self.xhat
        xdot = self.A @ self.xhat + self.B.flatten() * u + self.L @ residual
        self.xhat = self.xhat + cfg.TS * xdot
        return float(np.linalg.norm(residual))


# ─── Closed-loop simulation ──────────────────────────────────────────────────
def run_loop(K, seed, mode="healthy", fault_name="sensor_noise", severity=None,
             G=None, D=None, normaliser=None, threshold=None, device="cpu",
             observer=None, n_steps=cfg.CL_DURATION, scale=None):
    """Simulate the loop of Figure 2.

    mode : "healthy"    -> no fault
           "fault"      -> fault, no correction
           "gan"        -> fault, GAN monitor corrects the fed-back state
           "model"      -> fault, observer detector gates the fed-back state
    """
    rng = np.random.default_rng(seed)
    reference = np.array([cfg.CL_STEP_REF, 0.0, 0.0, 0.0])

    state = rng.uniform(-np.asarray(cfg.INIT_STATE_SPREAD),
                        np.asarray(cfg.INIT_STATE_SPREAD))
    proc_noise = rng.normal(0.0, cfg.PROCESS_NOISE_STD, size=(n_steps, 4))
    sens_noise = rng.normal(0.0, cfg.SENSOR_NOISE_STD, size=(n_steps, 4))

    t_f = n_steps if mode == "healthy" else n_steps // 4
    fault = make_fault("healthy" if mode == "healthy" else fault_name,
                       t_f, np.random.default_rng(seed + 10_000), severity, scale)

    if observer is not None:
        observer.reset()

    phys_fn = PhysicsResidual(normaliser, device) if normaliser is not None else None
    buffer = []
    corrected_state = None
    flagged = False

    true_states = np.zeros((n_steps, 4))
    applied_u = np.zeros(n_steps)

    for t in range(n_steps):
        measured = fault.corrupt_sensor(state + sens_noise[t], t)
        fed_back = measured

        buffer.append(np.concatenate([measured, [applied_u[t - 1] if t else 0.0]]))
        if len(buffer) > cfg.SEQ_LEN:
            buffer.pop(0)

        if mode == "gan" and len(buffer) == cfg.SEQ_LEN and t % UPDATE_EVERY == 0:
            window = normaliser.transform(np.stack(buffer)[None, ...])
            x = torch.as_tensor(window, dtype=torch.float32)
            res, gen = latent_search(
                G, x, D=D, device=device,
                weights={"rec": cfg.LAMBDA_REC, "adv": cfg.LAMBDA_ADV,
                         "smooth": cfg.LAMBDA_SMOOTH, "phys": cfg.LAMBDA_PHYS},
                phys_fn=phys_fn, steps=cfg.LATENT_STEPS, restarts=1)
            flagged = bool(res[0] >= threshold)
            corrected_state = normaliser.inverse(gen.numpy())[0, -1, :4]

        if mode == "gan" and flagged and corrected_state is not None:
            fed_back = corrected_state

        elif mode == "model" and observer is not None:
            r = observer.step(measured, applied_u[t - 1] if t else 0.0)
            if r >= threshold:
                # Conventional fallback: hold the observer estimate.
                fed_back = observer.xhat

        u_cmd = plant.saturate(float(-K @ (fed_back - reference)))
        u_applied = plant.saturate(fault.corrupt_actuator(u_cmd, t))

        true_states[t] = state
        applied_u[t] = u_applied

        state = plant.rk4_step(state, u_applied) + proc_noise[t]

        if abs(state[2]) > 1.0 or abs(state[0]) > 10.0:
            true_states[t + 1:] = true_states[t]
            applied_u[t + 1:] = applied_u[t]
            break

    return {"states": true_states, "u": applied_u, "reference": reference, "t_f": t_f}


# ─── Control performance metrics (eq. 19) ────────────────────────────────────
def control_metrics(result):
    """IAE, ISE, ITAE, settling time, overshoot, steady-state error, effort."""
    states = result["states"]
    x = states[:, 0]
    ref = result["reference"][0]
    n = len(x)
    t = np.arange(n) * cfg.TS

    e = ref - x
    iae = float(np.sum(np.abs(e)) * cfg.TS)
    ise = float(np.sum(e ** 2) * cfg.TS)
    itae = float(np.sum(t * np.abs(e)) * cfg.TS)

    # A fixed 2 % band is tighter than the steady-state noise floor of this
    # plant, which would report "never settled" for a response that has plainly
    # converged. The band is therefore the wider of the 2 % criterion and three
    # standard deviations of the residual error over the final tenth of the run.
    tail = max(1, n // 10)
    noise_floor = 3.0 * float(np.std(e[-tail:]))
    band = max(cfg.CL_SETTLE_BAND * abs(ref) if ref else cfg.CL_SETTLE_BAND,
               noise_floor)

    outside = np.where(np.abs(e) > band)[0]
    if not len(outside):
        settling = 0.0                      # inside the band from the start
    elif outside[-1] >= n - 1:
        settling = float("nan")             # genuinely never settles
    else:
        settling = float(t[outside[-1]])

    peak = float(np.max(x)) if ref >= 0 else float(np.min(x))
    overshoot = (peak - ref) / ref * 100.0 if ref else 0.0

    return {
        "iae": iae,
        "ise": ise,
        "itae": itae,
        "settling": settling,
        "overshoot": float(overshoot),
        "steady_error": float(np.mean(np.abs(e[-tail:]))),
        "effort": float(np.sum(result["u"] ** 2) * cfg.TS),
    }
