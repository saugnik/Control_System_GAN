"""
Fault models (Section 4.2).

Faults are injected *inside* the loop, matching Figure 2: a sensor fault
corrupts the measurement the controller acts on, so its effect propagates
through the control law rather than being painted onto a recorded trajectory
afterwards. Each fault exposes

    corrupt_sensor(y, t)   -> measurement handed to the controller
    corrupt_actuator(u, t) -> force actually applied to the plant

and is inert before its initiation time t_f.

Severity is dimensionless: it is a multiple of the healthy channel standard
deviation, supplied as `scale` and measured on the training split. This matters
because the closed-loop plant is tightly regulated -- the pole angle has a
standard deviation near 0.01 rad -- so a severity fixed in absolute units is
either invisible or trivially separable depending only on the controller gain.
Expressing it in units of the signal makes the sweep of Section 4.5 comparable
across channels and independent of the LQR design.
"""

import numpy as np

from experiments import config as cfg

# Drift severity is defined by the offset accumulated over this many steps.
DRIFT_HORIZON = 200


class Fault:
    """Base class: a no-op fault, used for healthy episodes."""

    name = "healthy"

    def __init__(self, t_f=0, rng=None, severity=None, scale=None):
        self.t_f = t_f
        self.rng = rng if rng is not None else np.random.default_rng()
        self.severity = severity
        # Fallback keeps the class usable before healthy statistics exist.
        self.scale = np.asarray(scale if scale is not None else cfg.FALLBACK_SCALE,
                                dtype=float)

    def active(self, t):
        return t >= self.t_f

    def corrupt_sensor(self, y, t):
        return y

    def corrupt_actuator(self, u, t):
        return u


# ─── Known faults (Section 4.2) ──────────────────────────────────────────────
class SensorNoise(Fault):
    """y_f = y + nu,  nu_i ~ N(0, (severity * sigma_i)^2)   (eq. 14)"""

    name = "sensor_noise"

    def corrupt_sensor(self, y, t):
        if not self.active(t):
            return y
        mult = self.severity if self.severity is not None else cfg.NOMINAL_SIGMA
        return y + self.rng.normal(0.0, mult * self.scale[:4], size=4)


class SensorDrift(Fault):
    """y_f = y + alpha (t - t_f)   (eq. 15), on DRIFT_CHANNELS.

    Severity is the offset reached after DRIFT_HORIZON steps, in units of the
    channel standard deviation.
    """

    name = "sensor_drift"

    def corrupt_sensor(self, y, t):
        if not self.active(t):
            return y
        mult = self.severity if self.severity is not None else cfg.NOMINAL_ALPHA
        out = y.copy()
        for ch in cfg.DRIFT_CHANNELS:
            alpha = mult * self.scale[ch] / DRIFT_HORIZON
            out[ch] += alpha * (t - self.t_f)
        return out


class StuckActuator(Fault):
    """u_f = u_s for t >= t_f   (eq. 16).

    Severity is the stuck value in units of the healthy input standard
    deviation; the anomaly is as much the collapse of input variance as the
    value itself.
    """

    name = "stuck_actuator"

    def corrupt_actuator(self, u, t):
        if not self.active(t):
            return u
        mult = self.severity if self.severity is not None else cfg.NOMINAL_STUCK
        return float(np.clip(mult * self.scale[4], -cfg.FORCE_MAX, cfg.FORCE_MAX))


# ─── Unseen faults (Section 4.6) ─────────────────────────────────────────────
class ActuatorBias(Fault):
    """Constant additive offset on the applied force, in units of the input std."""

    name = "actuator_bias"

    def corrupt_actuator(self, u, t):
        if not self.active(t):
            return u
        mult = self.severity if self.severity is not None else 1.0
        return u + mult * self.scale[4]


class SensorDropout(Fault):
    """Intermittent hold: with probability p the previous sample is repeated."""

    name = "sensor_dropout"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._held = None

    def corrupt_sensor(self, y, t):
        if not self.active(t):
            self._held = y.copy()
            return y
        p = self.severity if self.severity is not None else 0.3
        if self._held is not None and self.rng.random() < p:
            return self._held.copy()
        self._held = y.copy()
        return y


class SensorScaling(Fault):
    """Multiplicative gain error on all four measured channels."""

    name = "sensor_scaling"

    def corrupt_sensor(self, y, t):
        if not self.active(t):
            return y
        gain = self.severity if self.severity is not None else 1.3
        return y * gain


class AbruptSensorBias(Fault):
    """Step offset on the measured channels, in units of each channel's std."""

    name = "abrupt_sensor_bias"

    def corrupt_sensor(self, y, t):
        if not self.active(t):
            return y
        mult = self.severity if self.severity is not None else 1.0
        return y + mult * self.scale[:4]


class PartialActuatorLoss(Fault):
    """Loss of effectiveness: only a fraction of the commanded force is applied."""

    name = "partial_actuator_loss"

    def corrupt_actuator(self, u, t):
        if not self.active(t):
            return u
        eff = self.severity if self.severity is not None else 0.4
        return u * eff


# ─── Compound faults ─────────────────────────────────────────────────────────
class CompoundDriftNoise(Fault):
    """Simultaneous sensor drift and sensor noise."""

    name = "compound_drift_noise"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._drift = SensorDrift(self.t_f, self.rng, cfg.NOMINAL_ALPHA, self.scale)
        self._noise = SensorNoise(self.t_f, self.rng, cfg.NOMINAL_SIGMA * 0.6, self.scale)

    def corrupt_sensor(self, y, t):
        return self._noise.corrupt_sensor(self._drift.corrupt_sensor(y, t), t)


class CompoundSensorActuator(Fault):
    """Simultaneous sensor noise and partial actuator loss."""

    name = "compound_sensor_actuator"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._noise = SensorNoise(self.t_f, self.rng, cfg.NOMINAL_SIGMA * 0.6, self.scale)
        self._loss = PartialActuatorLoss(self.t_f, self.rng, 0.6, self.scale)

    def corrupt_sensor(self, y, t):
        return self._noise.corrupt_sensor(y, t)

    def corrupt_actuator(self, u, t):
        return self._loss.corrupt_actuator(u, t)


FAULT_REGISTRY = {
    "healthy": Fault,
    "sensor_noise": SensorNoise,
    "sensor_drift": SensorDrift,
    "stuck_actuator": StuckActuator,
    "actuator_bias": ActuatorBias,
    "sensor_dropout": SensorDropout,
    "sensor_scaling": SensorScaling,
    "abrupt_sensor_bias": AbruptSensorBias,
    "partial_actuator_loss": PartialActuatorLoss,
    "compound_drift_noise": CompoundDriftNoise,
    "compound_sensor_actuator": CompoundSensorActuator,
}


def make_fault(name, t_f, rng, severity=None, scale=None):
    return FAULT_REGISTRY[name](t_f=t_f, rng=rng, severity=severity, scale=scale)
