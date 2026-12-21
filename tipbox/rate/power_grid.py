"""
3-bus power grid model, rate-induced voltage collapse (Ritchie et al. 2023;
Budd and Wilson 2002; Ajjarapu and Lee 1992).

Parameters and governing equations follow Power_grid_model_bisection_P5.py and
Power_grid_model_plotting_critical_boundaries_regions_P5_v3.py from
hassanalkhayuon/rtippingreview. Reactive power demand follows a ramp-then-plateau
schedule Q_1(t) = Q1_0 + Q_shift / cosh(r * t) for t < 0 and Q1_0 + Q_shift for
t >= 0. At Q_shift = 4.5 (below the fold bifurcation at Q_shift = 5.34), slow
forcing (r_slow) tracks the upper voltage equilibrium while fast forcing (r_fast)
triggers rate-induced voltage collapse (V -> 0).
"""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax

from ..types import BoxModel
from ..utils import parameter, register_dataclass_pytree, sampling_stride


def _forcing_ramp(
    t: jnp.ndarray, r: float, q_shift: float, q1_0: float = 5.0
) -> jnp.ndarray:
    """Q_1(t) = q1_0 + q_shift / cosh(r * t) for t < 0, q1_0 + q_shift for t >= 0."""
    e = jnp.exp(-jnp.abs(r * t))
    sech = (2.0 * e) / (1.0 + e * e)
    return jnp.where(t < 0.0, q1_0 + q_shift * sech, q1_0 + q_shift)


@register_dataclass_pytree
@dataclass(frozen=True)
class PowerGridRateConfig:
    """Configuration for the 3-bus power grid model (rate-induced)."""

    # Generator parameters (Ritchie et al. 2023 / Budd & Wilson 2002)
    M: float = parameter(0.3, "Generator inertia constant.", "dimensionless")
    d_m: float = parameter(0.05, "Generator damping coefficient.", "dimensionless")
    P_m: float = parameter(1.0, "Mechanical power input to the generator.", "p.u.")

    # Dynamic load parameters
    K_pw: float = parameter(0.4, "Active power frequency sensitivity.", "p.u.")
    K_pv: float = parameter(0.3, "Active power voltage sensitivity.", "p.u.")
    K_qw: float = parameter(-0.03, "Reactive power frequency sensitivity.", "p.u.")
    K_qv: float = parameter(-2.8, "Reactive power linear voltage sensitivity.", "p.u.")
    K_qv2: float = parameter(
        2.1, "Reactive power quadratic voltage sensitivity.", "p.u."
    )
    T: float = parameter(8.5, "Load voltage recovery time constant.", "model time")
    P_0: float = parameter(0.6, "Constant active load offset.", "p.u.")
    Q_0: float = parameter(1.3, "Constant reactive load offset.", "p.u.")
    P_1: float = parameter(5.0, "Real power demand of the load.", "p.u.")

    # Network parameters
    V_m: float = parameter(1.0, "Generator bus voltage magnitude.", "p.u.")
    Y_m: float = parameter(5.0, "Generator-to-load line admittance.", "p.u.")
    theta_m: float = parameter(
        -5.0 * math.pi / 180.0, "Generator-to-load line phase angle.", "rad"
    )
    V_0prime: float = parameter(2.5, "Equivalent infinite-bus voltage.", "p.u.")
    Y_0prime: float = parameter(8.0, "Equivalent network admittance.", "p.u.")
    theta_0prime: float = parameter(
        -12.0 * math.pi / 180.0, "Equivalent network phase angle.", "rad"
    )

    # Initial equilibrium at Q1_0 = 5.0, P_1 = 5.0
    initial_delta_m: float = parameter(
        0.0695047955, "Mean initial generator phase angle.", "rad"
    )
    initial_w_m: float = parameter(
        0.0, "Mean initial generator angular velocity.", "rad / model time"
    )
    initial_delta: float = parameter(
        -0.0923121198, "Mean initial load voltage phase angle.", "rad"
    )
    initial_V: float = parameter(
        1.51506595, "Mean initial load voltage magnitude.", "p.u."
    )

    # Forcing parameters
    Q1_0: float = parameter(5.0, "Initial reactive power demand.", "p.u.")
    Q_shift: float = parameter(
        4.5,
        "Reactive power demand increase above Q1_0 (below the fold at 5.34).",
        "p.u.",
    )
    r_slow: float = parameter(10.0, "Null forcing rate (tracking).", "1 / model time")
    r_fast: float = parameter(
        130.0, "Forced ramp rate (rate-induced collapse).", "1 / model time"
    )

    # Noise and integration controls
    sigma_delta_m: float = parameter(
        0.0,
        "Generator-angle diffusion coefficient before noise scaling.",
        "rad / sqrt(model time)",
    )
    sigma_w_m: float = parameter(
        0.05,
        "Generator-frequency diffusion coefficient before noise scaling.",
        "rad / model time^(3/2)",
    )
    sigma_delta: float = parameter(
        0.02,
        "Load-angle diffusion coefficient before noise scaling.",
        "rad / sqrt(model time)",
    )
    sigma_V: float = parameter(
        0.05,
        "Load-voltage diffusion coefficient before noise scaling.",
        "p.u. / sqrt(model time)",
    )
    sigma_ic: float = parameter(
        0.002,
        "Initial-state standard deviation in make_trajectory; simulate uses the configured mean.",
        "state",
    )
    dt: float = parameter(
        0.001,
        "Default output spacing; dt_inner controls RK4 integration.",
        "model time",
    )
    dt_inner: float = parameter(0.0005, "RK4 integration step.", "model time")
    t_start: float = parameter(-1.0, "Simulation start time.", "model time")
    t_end: float = parameter(
        0.5,
        "End time when make_trajectory is called without num_samples; explicit num_samples sets the end time.",
        "model time",
    )
    V_collapse_threshold: float = parameter(
        0.5,
        "Load voltage magnitude threshold for the blackout classifier.",
        "p.u.",
    )

    @classmethod
    def default(cls) -> "PowerGridRateConfig":
        """Return default configuration."""
        return cls()


def _drift(
    state: jnp.ndarray, q_1: jnp.ndarray, cfg: PowerGridRateConfig
) -> jnp.ndarray:
    """Right-hand side of the 4D power-grid ODE (Ritchie et al. 2023)."""
    delta_m, w_m, delta, V = state[0], state[1], state[2], state[3]
    sin_tm = jnp.sin(cfg.theta_m)
    cos_tm = jnp.cos(cfg.theta_m)
    sin_t0 = jnp.sin(cfg.theta_0prime)
    cos_t0 = jnp.cos(cfg.theta_0prime)

    p_l = (
        -cfg.V_0prime * V * cfg.Y_0prime * jnp.sin(delta + cfg.theta_0prime)
        - cfg.V_m * V * cfg.Y_m * jnp.sin(delta - delta_m + cfg.theta_m)
        + (cfg.Y_0prime * sin_t0 + cfg.Y_m * sin_tm) * (V * V)
    )
    q_l = (
        cfg.V_0prime * V * cfg.Y_0prime * jnp.cos(delta + cfg.theta_0prime)
        + cfg.V_m * V * cfg.Y_m * jnp.cos(delta - delta_m + cfg.theta_m)
        - (cfg.Y_0prime * cos_t0 + cfg.Y_m * cos_tm) * (V * V)
    )
    p_e = (
        -cfg.V_m * V * cfg.Y_m * jnp.sin(delta - delta_m - cfg.theta_m)
        - (cfg.V_m * cfg.V_m) * cfg.Y_m * sin_tm
    )

    d_delta_m = w_m
    d_w_m = (-cfg.d_m * w_m + cfg.P_m - p_e) / cfg.M
    d_delta = (
        -cfg.K_qv * V - cfg.K_qv2 * (V * V) + q_l - cfg.Q_0 - q_1
    ) / cfg.K_qw
    d_V = (
        cfg.K_pw * cfg.K_qv2 * (V * V)
        + (cfg.K_pw * cfg.K_qv - cfg.K_qw * cfg.K_pv) * V
        + cfg.K_pw * (cfg.Q_0 + q_1 - q_l)
        - cfg.K_qw * (cfg.P_0 + cfg.P_1 - p_l)
    ) / (cfg.T * cfg.K_qw * cfg.K_pv)

    return jnp.array([d_delta_m, d_w_m, d_delta, d_V], dtype=state.dtype)


def _rk4_step(
    state: jnp.ndarray,
    q_cur: jnp.ndarray,
    q_mid: jnp.ndarray,
    q_next: jnp.ndarray,
    dt: float,
    cfg: PowerGridRateConfig,
) -> jnp.ndarray:
    """Single RK4 step, clamping voltage at 0 after collapse (terminal blackout)."""
    k1 = _drift(state, q_cur, cfg)
    k2 = _drift(state + 0.5 * dt * k1, q_mid, cfg)
    k3 = _drift(state + 0.5 * dt * k2, q_mid, cfg)
    k4 = _drift(state + dt * k3, q_next, cfg)
    nxt = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    state_finite = jnp.isfinite(state).all()
    nxt_finite = jnp.isfinite(nxt).all()
    collapsed = state_finite & ((state[3] <= 0.0) | (nxt_finite & (nxt[3] <= 0.0)))
    frozen = jnp.array([state[0], state[1], state[2], 0.0], dtype=state.dtype)
    return jnp.where(collapsed, frozen, nxt)


class PowerGridRateModel(BoxModel):
    """3-bus power grid model with rate-induced voltage collapse (Ritchie et al. 2023)."""

    config_class = PowerGridRateConfig

    state_names = (
        "generator_angle",
        "generator_frequency",
        "load_angle",
        "load_voltage",
    )
    observable_names = (
        "load_voltage",
        "generator_angle",
        "generator_frequency",
        "load_angle",
    )
    noise_dimension = 4
    integration_step_field = "dt_inner"
    integration_method = "RK4 drift with additive Euler noise"
    uses_midpoint_forcing = True
    forcing_name = "reactive_power_demand"
    time_unit = "model time"

    def __init__(self, config=None, **parameters):
        super().__init__(config=config, **parameters)
        for name in ("M", "T", "K_qw", "K_pv"):
            val = getattr(self._config, name)
            if isinstance(val, jax.core.Tracer):
                continue
            if isinstance(val, bool):
                raise TypeError(f"{name} must be a real number, not bool")
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be finite and non-zero") from exc
            if not math.isfinite(fval) or fval == 0.0:
                raise ValueError(f"{name} must be finite and non-zero")

    def _mean_initial_state(self) -> jnp.ndarray:
        return jnp.array(
            [
                self._config.initial_delta_m,
                self._config.initial_w_m,
                self._config.initial_delta,
                self._config.initial_V,
            ]
        )

    def _initial_state(self, key, null_simulation):
        noise = jax.random.normal(key, (4,))
        return self._mean_initial_state() + self._config.sigma_ic * noise

    def _forcing(self, time, null_simulation, param_end_multiplier):
        return self._Q_schedule(time, null_simulation)

    def _Q_schedule(self, t: jnp.ndarray, null_simulation: bool) -> jnp.ndarray:
        r = self._config.r_slow if null_simulation else self._config.r_fast
        return _forcing_ramp(t, r, self._config.Q_shift, self._config.Q1_0)

    def _observe(self, path: jnp.ndarray) -> jnp.ndarray:
        # Expose load_voltage first so scalar/0-column consumers see voltage collapse directly.
        return jnp.stack([path[:, 3], path[:, 0], path[:, 1], path[:, 2]], axis=-1)

    def _integrate(
        self, time, forcing, dt, noise, state, innovations, midpoint_forcing
    ):
        scale = (
            jnp.array(
                [
                    self._config.sigma_delta_m,
                    self._config.sigma_w_m,
                    self._config.sigma_delta,
                    self._config.sigma_V,
                ]
            )
            * noise
            * jnp.sqrt(dt)
        )
        path = self._simulate_path(
            forcing[:-1], midpoint_forcing, forcing[1:], dt, state, scale, innovations
        )
        return path, scale

    def _simulate_path(
        self,
        q_cur: jnp.ndarray,
        q_mid: jnp.ndarray,
        q_next: jnp.ndarray,
        dt: float,
        initial_state: jnp.ndarray,
        noise_scale: jnp.ndarray,
        noise: jnp.ndarray,
    ) -> jnp.ndarray:
        """Integrate the 4D power-grid ODE with RK4 drift and additive Euler noise."""

        def step(state, inputs):
            qc, qm, qn, noise_t = inputs
            det_next = _rk4_step(state, qc, qm, qn, dt, self._config)
            state_finite = jnp.isfinite(state).all()
            det_finite = jnp.isfinite(det_next).all()
            collapsed = (
                state_finite
                & det_finite
                & ((state[3] <= 0.0) | (det_next[3] <= 0.0))
            )
            noisy_next = det_next + noise_scale * noise_t
            clamped_v = jnp.where(
                jnp.isfinite(noisy_next[3]),
                jnp.maximum(noisy_next[3], 0.0),
                noisy_next[3],
            )
            noisy_next = noisy_next.at[3].set(clamped_v)
            state_next = jnp.where(collapsed, det_next, noisy_next)
            return state_next, state_next

        _, states = lax.scan(step, initial_state, (q_cur, q_mid, q_next, noise))
        return jnp.concatenate([initial_state[None, :], states], axis=0)

    def simulate(
        self,
        key: jax.random.PRNGKey,
        total_len: int,
        sigma_tilde: float = 0.01,
        initial_state: jnp.ndarray | None = None,
        noise: jnp.ndarray | None = None,
        null_simulation: bool = False,
    ):
        """Simulate rate-induced power-grid voltage collapse on [t_start, t_end]."""
        key_noise, _ = jax.random.split(key)

        dt_out = self._config.dt
        dt_inner = self._config.dt_inner
        step = sampling_stride(dt_out, dt_inner)
        if (
            not math.isfinite(self._config.t_start)
            or not math.isfinite(self._config.t_end)
            or self._config.t_end <= self._config.t_start
        ):
            raise ValueError("t_start and t_end must be finite with t_end > t_start")
        if not math.isfinite(sigma_tilde) or sigma_tilde < 0.0:
            raise ValueError("sigma_tilde must be finite and nonnegative")

        span = self._config.t_end - self._config.t_start
        raw_steps = span / dt_inner
        rounded_steps = round(raw_steps)
        n_inner = (
            rounded_steps
            if math.isclose(rounded_steps * dt_inner, span, rel_tol=1e-7)
            else math.ceil(raw_steps)
        )
        if n_inner < 2:
            raise ValueError(
                "Simulation interval must contain at least two integration steps"
            )
        time_inner = self._config.t_start + jnp.arange(n_inner) * dt_inner
        q_inner = self._Q_schedule(time_inner, null_simulation)
        t_mid = self._config.t_start + (2 * jnp.arange(n_inner - 1) + 1) * (
            0.5 * dt_inner
        )
        q_mid = self._Q_schedule(t_mid, null_simulation)
        q_cur, q_next = q_inner[:-1], q_inner[1:]

        if initial_state is None:
            initial_state = self._mean_initial_state()
        initial_state = jnp.atleast_1d(jnp.asarray(initial_state, dtype=float))
        if initial_state.shape != (4,) or not bool(jnp.isfinite(initial_state).all()):
            raise ValueError("initial_state must be finite and shaped (4,)")

        n_steps = q_cur.shape[0]
        if noise is not None:
            noise_arr = jnp.asarray(noise, dtype=float)
            if noise_arr.shape != (n_steps, 4) or not bool(
                jnp.isfinite(noise_arr).all()
            ):
                raise ValueError(f"noise must be finite and shaped {(n_steps, 4)}")

        deterministic = sigma_tilde <= 1e-9
        if deterministic:
            noise_scale = jnp.zeros(4)
            if noise is None:
                noise_arr = jnp.zeros((n_steps, 4))
        else:
            noise_scale = (
                jnp.array(
                    [
                        self._config.sigma_delta_m,
                        self._config.sigma_w_m,
                        self._config.sigma_delta,
                        self._config.sigma_V,
                    ]
                )
                * jnp.sqrt(dt_inner)
                * sigma_tilde
            )
            if noise is None:
                noise_arr = jax.random.normal(key_noise, (n_steps, 4))

        path_inner = self._simulate_path(
            q_cur, q_mid, q_next, dt_inner, initial_state, noise_scale, noise_arr
        )

        time = time_inner[::step]
        path = path_inner[::step]
        q_t = q_inner[::step]

        voltage = path[:, 3]
        sigma_float = float(jnp.max(noise_scale))
        return time, voltage, q_t, sigma_float, path

    def is_tipped(
        self,
        trajectory: jnp.ndarray,
        time=None,
        param_values=None,
        **kwargs,
    ) -> bool:
        """True if trajectory is finite and load voltage falls below V_collapse_threshold."""
        if not bool(jnp.isfinite(trajectory).all()):
            return False
        voltage = trajectory[:, 0] if trajectory.ndim == 2 else trajectory
        return bool(jnp.any(voltage < self._config.V_collapse_threshold))

    def locate_transition(
        self,
        trajectory: jnp.ndarray,
        null_simulation: bool,
        time=None,
        param_values=None,
        **kwargs,
    ):
        """Return index where t crosses 0 (demand ramp peaks/plateaus) for forced runs."""
        if null_simulation:
            return int(trajectory.shape[0] // 2)
        if time is None or time[0] > 0 or time[-1] < 0:
            return None
        time = jnp.asarray(time)
        return int(jnp.searchsorted(time, 0.0, side="left"))
