import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

import tipbox
from tipbox.models import PowerGridRate, PowerGridRateConfig
from tipbox.rate.power_grid import _drift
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
