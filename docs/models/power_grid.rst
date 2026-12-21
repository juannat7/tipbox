3-bus power grid
================

``r_power_grid`` · ``tipbox.models.PowerGridRate``

Usage
-----

With the default configuration, ``make_trajectory()`` returns a ``(1501, 4)``
observation array with load voltage :math:`V` in column ``0``, followed by
``(generator_angle, generator_frequency, load_angle)``:

.. code-block:: python

   from tipbox.models import PowerGridRate

   model = PowerGridRate()
   result = model.make_trajectory(noise=0.01, seed=0)
   voltage = result.trajectory[:, 0]  # shape (1501,)

   control = model.make_trajectory(noise=0.01, seed=0, null_simulation=True)

Through ``tipbox.generate.generate()``, the full trajectory is a 1D load-voltage
series of shape ``(1500,)``, and the 4D physical state
``(delta_m, w_m, delta, V)`` is stored in ``metadata["state_trajectory"]``:

.. code-block:: python

   import jax
   import tipbox

   full, segment, info = tipbox.generate.generate(
       jax.random.PRNGKey(0),
       tipping_type="r_power_grid",
       context_samples=400,
       buffer_samples=400,
       sigma_tilde=0.01,
   )
   voltage = full.trajectory                      # shape (1500,)
   state_path = full.metadata["state_trajectory"] # shape (1500, 4)

Equations and forcing
---------------------

The 3-bus power grid couples a synchronous generator (angle :math:`\delta_m`,
angular velocity :math:`\omega_m`) and an infinite-bus network to a dynamic load
bus (voltage angle :math:`\delta`, voltage magnitude :math:`V`):

.. math::

   \dot{\delta}_m &= \omega_m,\\
   \dot{\omega}_m &= \frac{-d_m \omega_m + P_m - P_e(\delta_m, \delta, V)}{M},\\
   \dot{\delta} &= \frac{-K_{qv} V - K_{qv2} V^2 + Q_l(\delta_m, \delta, V) - Q_0 - Q_1(t)}{K_{qw}},\\
   \dot{V} &= \frac{K_{pw} K_{qv2} V^2 + (K_{pw} K_{qv} - K_{qw} K_{pv}) V + K_{pw} (Q_0 + Q_1(t) - Q_l) - K_{qw} (P_0 + P_1 - P_l)}{T K_{qw} K_{pv}},

with real and reactive bus powers

.. math::

   P_l &= -V_0' V Y_0' \sin(\delta + \theta_0') - V_m V Y_m \sin(\delta - \delta_m + \theta_m) + (Y_0' \sin\theta_0' + Y_m \sin\theta_m) V^2,\\
   Q_l &= V_0' V Y_0' \cos(\delta + \theta_0') + V_m V Y_m \cos(\delta - \delta_m + \theta_m) - (Y_0' \cos\theta_0' + Y_m \cos\theta_m) V^2,\\
   P_e &= -V_m V Y_m \sin(\delta - \delta_m - \theta_m) - V_m^2 Y_m \sin\theta_m.

Reactive demand follows a smooth ramp-then-plateau schedule in absolute model
time:

.. math::

   Q_1(t) = \begin{cases}
       Q_{1,0} + Q_{\rm shift} / \cosh(r t), & t < 0,\\
       Q_{1,0} + Q_{\rm shift}, & t \ge 0.
   \end{cases}

Forced runs use ``r_fast`` and null runs use ``r_slow``. At the default
``Q_shift = 4.5`` (strictly below the static fold bifurcation at ``5.34``), slow
ramping tracks the upper equilibrium while fast ramping triggers rate-induced
voltage collapse. Finite crossings of :math:`V \le 0` clamp voltage at zero as a
terminal blackout; nonfinite solver failures are not clamped or classified as
blackouts. Drift is integrated with RK4 using midpoint forcing values and
additive Euler-Maruyama noise. The extraction marker is the first index with
:math:`t \ge 0`.

Parameters and defaults
-----------------------

.. model-parameters:: r_power_grid

References: `Ritchie et al. (2023)
<https://doi.org/10.5194/esd-14-669-2023>`_, `Budd and Wilson (2002)
<https://doi.org/10.1109/TCSI.2002.1001947>`_, and `Ajjarapu and Lee (1992)
<https://doi.org/10.1109/59.141738>`_.
