from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import tipbox
from tipbox.datasets import generate_dataset
from tipbox.models import PowerGridRate, PowerGridRateConfig
from tipbox.rate.power_grid import _drift, _forcing_ramp
from tipbox.registry import get_rate_systems, get_system_info, list_systems


def test_power_grid_registered():
    assert "r_power_grid" in list_systems()
    assert "r_power_grid" in get_rate_systems()
    spec = get_system_info("r_power_grid")
    assert spec.rate_system == "power_grid"
    assert spec.model_cls is PowerGridRate
    assert spec.config_cls is PowerGridRateConfig


def test_power_grid_initial_equilibrium():
    cfg = PowerGridRateConfig()
    x0 = jnp.array(
        [cfg.initial_delta_m, cfg.initial_w_m, cfg.initial_delta, cfg.initial_V]
    )
    residual = _drift(x0, jnp.asarray(cfg.Q1_0), cfg)
    assert float(jnp.linalg.norm(residual)) < 1e-4


def test_power_grid_deterministic_tracking_matches_scipy():
    model = PowerGridRate()
    cfg = model.config
    res = model.make_trajectory(noise=0.0, null_simulation=True, seed=0)

    assert res.trajectory.shape == (1501, 4)
    assert bool(jnp.isfinite(res.trajectory).all())
    assert not model.is_tipped(res.trajectory)

    # Compare against scipy.integrate.solve_ivp using pure NumPy RHS
    x0 = np.asarray(res.metadata["initial_state"], dtype=float)
    sin_tm, cos_tm = np.sin(cfg.theta_m), np.cos(cfg.theta_m)
    sin_t0, cos_t0 = np.sin(cfg.theta_0prime), np.cos(cfg.theta_0prime)

    def rhs(t, y):
        dm, wm, d, V = y
        q_1 = cfg.Q1_0 + cfg.Q_shift / np.cosh(cfg.r_slow * t) if t < 0.0 else cfg.Q1_0 + cfg.Q_shift
        p_l = (
            -cfg.V_0prime * V * cfg.Y_0prime * np.sin(d + cfg.theta_0prime)
            - cfg.V_m * V * cfg.Y_m * np.sin(d - dm + cfg.theta_m)
            + (cfg.Y_0prime * sin_t0 + cfg.Y_m * sin_tm) * (V * V)
        )
        q_l = (
            cfg.V_0prime * V * cfg.Y_0prime * np.cos(d + cfg.theta_0prime)
            + cfg.V_m * V * cfg.Y_m * np.cos(d - dm + cfg.theta_m)
            - (cfg.Y_0prime * cos_t0 + cfg.Y_m * cos_tm) * (V * V)
        )
        p_e = -cfg.V_m * V * cfg.Y_m * np.sin(d - dm - cfg.theta_m) - (cfg.V_m**2) * cfg.Y_m * sin_tm
        return np.array(
            [
                wm,
                (-cfg.d_m * wm + cfg.P_m - p_e) / cfg.M,
                (-cfg.K_qv * V - cfg.K_qv2 * (V * V) + q_l - cfg.Q_0 - q_1) / cfg.K_qw,
                (
                    cfg.K_pw * cfg.K_qv2 * (V * V)
                    + (cfg.K_pw * cfg.K_qv - cfg.K_qw * cfg.K_pv) * V
                    + cfg.K_pw * (cfg.Q_0 + q_1 - q_l)
                    - cfg.K_qw * (cfg.P_0 + cfg.P_1 - p_l)
                )
                / (cfg.T * cfg.K_qw * cfg.K_pv),
            ],
            dtype=float,
        )

    t_eval = np.asarray(res.time, dtype=float)
    sol = solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        x0,
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    assert sol.success
    max_v_err = float(np.max(np.abs(np.asarray(res.trajectory[:, 0]) - sol.y[3])))
    assert max_v_err < 1e-3


def test_power_grid_deterministic_rate_induced_collapse():
    model = PowerGridRate()
    res = model.make_trajectory(noise=0.0, null_simulation=False, seed=0)

    assert res.trajectory.shape == (1501, 4)
    assert bool(jnp.isfinite(res.trajectory).all())
    assert model.is_tipped(res.trajectory)
    assert float(res.trajectory[-1, 0]) == 0.0


def test_power_grid_generate_forced_and_null():
    key = jax.random.PRNGKey(7)
    k1, k2 = jax.random.split(key)

    full_tip, seg_tip, info_tip = tipbox.generate.generate(
        k1,
        tipping_type="r_power_grid",
        null_simulation=False,
        context_samples=400,
        excluded_samples=1,
        buffer_samples=400,
        sigma_tilde=0.01,
    )
    assert seg_tip.trajectory.shape == (400,)
    assert info_tip["label"] == "rate"
    assert info_tip["system_name"] == "r_power_grid"
    assert bool(jnp.isfinite(full_tip.trajectory).all())

    full_null, seg_null, info_null = tipbox.generate.generate(
        k2,
        tipping_type="r_power_grid",
        null_simulation=True,
        context_samples=400,
        excluded_samples=1,
        buffer_samples=400,
        sigma_tilde=0.01,
    )
    assert seg_null.trajectory.shape == (400,)
    assert info_null["label"] == "null"
    assert bool(jnp.isfinite(full_null.trajectory).all())


@pytest.mark.parametrize("param", ["M", "T", "K_qw", "K_pv"])
@pytest.mark.parametrize("bad_value", [0.0, float("nan"), float("inf")])
def test_power_grid_rejects_invalid_divisors_in_both_paths(param, bad_value):
    with pytest.raises(ValueError, match=param):
        PowerGridRate(**{param: bad_value})

    bad_cfg = replace(PowerGridRateConfig(), **{param: bad_value, "Q_shift": 0.0})
    with pytest.raises(ValueError, match=param):
        tipbox.generate.generate(
            jax.random.PRNGKey(0),
            tipping_type="r_power_grid",
            context_samples=100,
            buffer_samples=100,
            sigma_tilde=0.0,
            max_attempts=1,
            config=bad_cfg,
        )


def test_power_grid_nonfinite_solver_failure_not_labeled_as_blackout():
    # Valid non-zero divisors, but a tiny divisor scale triggers float32 RK4 overflow
    # to nonfinite values on the first step (must not be clamped into a fake blackout).
    unstable_cfg = PowerGridRateConfig(M=1e-35, Q_shift=0.0)
    model = PowerGridRate(config=unstable_cfg)

    res = model.make_trajectory(noise=0.0, null_simulation=False, seed=0)
    assert not bool(jnp.isfinite(res.trajectory).all())
    assert not model.is_tipped(res.trajectory)

    with pytest.raises(RuntimeError):
        generate_dataset(
            model,
            context_samples=100,
            num_tipping=1,
            num_controls=0,
            noise=0.0,
            max_attempts=1,
        )

    with pytest.raises(RuntimeError):
        tipbox.generate.generate(
            jax.random.PRNGKey(0),
            tipping_type="r_power_grid",
            null_simulation=False,
            context_samples=100,
            buffer_samples=100,
            sigma_tilde=0.0,
            max_attempts=1,
            config=unstable_cfg,
        )


@pytest.mark.parametrize("bad_dt", [0.00125, 0.0, -0.001])
def test_power_grid_rejects_invalid_sample_spacing_in_both_paths(bad_dt):
    cfg = PowerGridRateConfig(dt=bad_dt, dt_inner=0.0005)
    model = PowerGridRate(config=cfg)

    with pytest.raises(ValueError):
        model.make_trajectory(noise=0.0, seed=0)

    with pytest.raises(ValueError):
        tipbox.generate.generate(
            jax.random.PRNGKey(0),
            tipping_type="r_power_grid",
            context_samples=100,
            buffer_samples=100,
            sigma_tilde=0.0,
            max_attempts=1,
            config=cfg,
        )


def test_power_grid_validates_initial_state_and_noise_in_both_paths():
    model = PowerGridRate()
    bad_states = [
        [0.0, 0.0, 0.0, float("nan")],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, float("inf")],
    ]
    for bad_state in bad_states:
        with pytest.raises(ValueError, match="initial_state"):
            model.make_trajectory(initial_state=bad_state, noise=0.0, seed=0)
        with pytest.raises(ValueError, match="initial_state"):
            tipbox.generate.generate(
                jax.random.PRNGKey(0),
                tipping_type="r_power_grid",
                context_samples=100,
                buffer_samples=100,
                sigma_tilde=0.01,
                max_attempts=1,
                initial_state=bad_state,
            )

    # Wrong noise shape (broadcast trap) and nonfinite innovations
    bad_noise_shape = np.zeros((2999, 1), dtype=float)
    bad_noise_nan = np.zeros((2999, 4), dtype=float)
    bad_noise_nan[10, 3] = float("nan")
    for bad_noise in (bad_noise_shape, bad_noise_nan):
        with pytest.raises(ValueError):
            model.make_trajectory(
                num_samples=1500, innovations=bad_noise, noise=0.01, seed=0
            )
        with pytest.raises(ValueError, match="noise"):
            tipbox.generate.generate(
                jax.random.PRNGKey(0),
                tipping_type="r_power_grid",
                context_samples=100,
                buffer_samples=100,
                sigma_tilde=0.01,
                max_attempts=1,
                noise=bad_noise,
            )


def test_power_grid_jax_jit_and_angle_differentiation():
    cfg = PowerGridRateConfig()
    x0 = jnp.array(
        [cfg.initial_delta_m, cfg.initial_w_m, cfg.initial_delta, cfg.initial_V],
        dtype=jnp.float32,
    )
    q0 = jnp.asarray(cfg.Q1_0, dtype=jnp.float32)

    jitted_drift = jax.jit(_drift)(x0, q0, cfg)
    eager_drift = _drift(x0, q0, cfg)
    # In float32, XLA fusion can shift q_l by ~1 ULP (~1e-6), scaled by 1/|K_qw| (~33x).
    np.testing.assert_allclose(
        np.asarray(jitted_drift), np.asarray(eager_drift), rtol=1e-5, atol=1e-4
    )

    for angle_field in ("theta_m", "theta_0prime"):
        base_angle = jnp.asarray(getattr(cfg, angle_field), dtype=jnp.float32)

        def drift_wrt_angle(angle, field_name=angle_field):
            return _drift(x0, q0, replace(cfg, **{field_name: angle}))

        jac = jax.jacfwd(drift_wrt_angle)(base_angle)
        assert bool(jnp.isfinite(jac).all())
        eps = jnp.asarray(1e-4, dtype=jnp.float32)
        fd = (drift_wrt_angle(base_angle + eps) - drift_wrt_angle(base_angle - eps)) / (
            2.0 * eps
        )
        np.testing.assert_allclose(np.asarray(jac), np.asarray(fd), rtol=2e-2, atol=1e-3)


def test_power_grid_forcing_rate_jacfwd_finite_in_float32():
    t = jnp.linspace(-1.0, 0.5, 1501, dtype=jnp.float32)
    r = jnp.asarray(130.0, dtype=jnp.float32)
    q_shift = jnp.asarray(4.5, dtype=jnp.float32)
    q1_0 = jnp.asarray(5.0, dtype=jnp.float32)

    q_vals = _forcing_ramp(t, r, q_shift, q1_0)
    assert bool(jnp.isfinite(q_vals).all())
    # Plateau retained for nonnegative times
    np.testing.assert_allclose(
        np.asarray(q_vals[t >= 0.0]), float(q1_0 + q_shift), rtol=0.0, atol=1e-6
    )

    dq_dr = jax.jacfwd(lambda rate: _forcing_ramp(t, rate, q_shift, q1_0))(r)
    assert bool(jnp.isfinite(dq_dr).all())
    assert np.all(np.asarray(dq_dr[t >= 0.0]) == 0.0)

    # Check against finite differences in the active ramp window near t = -0.02
    t_active = jnp.array([-0.04, -0.02, -0.01, -0.005], dtype=jnp.float32)
    dq_active = jax.jacfwd(lambda rate: _forcing_ramp(t_active, rate, q_shift, q1_0))(r)
    eps = jnp.asarray(1e-2, dtype=jnp.float32)
    fd_active = (
        _forcing_ramp(t_active, r + eps, q_shift, q1_0)
        - _forcing_ramp(t_active, r - eps, q_shift, q1_0)
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        np.asarray(dq_active), np.asarray(fd_active), rtol=2e-2, atol=1e-4
    )

    # Pre-collapse voltage sensitivity with respect to r stays finite in float32
    cfg = PowerGridRateConfig()
    model = PowerGridRate(config=cfg)
    x0 = model._mean_initial_state().astype(jnp.float32)
    time_pre = jnp.arange(-1.0, 0.0, cfg.dt_inner, dtype=jnp.float32)
    t_mid = time_pre[:-1] + jnp.asarray(0.5 * cfg.dt_inner, dtype=jnp.float32)
    zeros_noise = jnp.zeros((time_pre.shape[0] - 1, 4), dtype=jnp.float32)
    zeros_scale = jnp.zeros(4, dtype=jnp.float32)

    def pre_collapse_voltage(rate):
        q = _forcing_ramp(time_pre, rate, q_shift, q1_0)
        qm = _forcing_ramp(t_mid, rate, q_shift, q1_0)
        path = model._simulate_path(
            q[:-1], qm, q[1:], cfg.dt_inner, x0, zeros_scale, zeros_noise
        )
        return path[-1, 3]

    dv_dr = jax.jacfwd(pre_collapse_voltage)(r)
    assert bool(jnp.isfinite(dv_dr))


def test_power_grid_parameter_sensitivities_through_constructor():
    cfg = PowerGridRateConfig()
    for param in ("M", "T", "K_qw", "K_pv"):
        base_val = float(getattr(cfg, param))

        def voltage(val, name=param):
            model = PowerGridRate(**{name: val})
            return model.simulate(jax.random.PRNGKey(0), 1500, sigma_tilde=0.0)[1][999]

        sens = jax.jacfwd(voltage)(base_val)
        assert bool(jnp.isfinite(sens))


def test_power_grid_time_grid_alignment_between_generate_and_make_trajectory():
    model = PowerGridRate()
    time_sim, voltage_sim, q_sim, _, _ = model.simulate(
        jax.random.PRNGKey(0), 1500, sigma_tilde=0.0, null_simulation=False
    )
    traj = model.make_trajectory(seed=0, noise=0.0, null_simulation=False)

    assert time_sim.shape == (1500,)
    assert traj.time.shape == (1501,)
    np.testing.assert_array_equal(np.asarray(time_sim), np.asarray(traj.time[:-1]))

    sim_idx = model.locate_transition(
        voltage_sim, null_simulation=False, time=time_sim, param_values=q_sim
    )
    traj_idx = model.locate_transition(
        traj.trajectory,
        null_simulation=False,
        time=traj.time,
        param_values=traj.param_values,
    )
    assert sim_idx == 1000
    assert traj_idx == 1000

    full_tip, seg_tip, _info_tip = tipbox.generate.generate(
        jax.random.PRNGKey(0),
        tipping_type="r_power_grid",
        null_simulation=False,
        context_samples=200,
        excluded_samples=1,
        buffer_samples=200,
        sigma_tilde=0.01,
    )
    assert seg_tip.trajectory.shape == (200,)
    assert full_tip.metadata["transition_index"] == 1000
    assert seg_tip.metadata["transition_index"] == 1000
    np.testing.assert_array_equal(
        np.asarray(full_tip.time), np.asarray(traj.time[:-1])
    )


def test_power_grid_generate_dataset_defaults():
    batch = generate_dataset(
        PowerGridRate(),
        context_samples=200,
        num_tipping=3,
        num_controls=3,
        noise=0.01,
        seed=0,
    )
    assert batch.observations.shape == (6, 200, 4)
    assert np.array_equal(batch.labels, np.array([0, 0, 0, 1, 1, 1]))
    assert np.isfinite(batch.observations).all()
