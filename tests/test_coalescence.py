"""
Tests for the collision kernel and the coalescence operator.

The operator is validated against an exact answer by running it alone in a
box (no condensation or settling) with the Golovin kernel K = b (v_i + v_j),
for which the Smoluchowski equation has an analytic solution, and with the
Hall kernel on the standard Berry-Reinhardt / Bott (1998) rain case. The box
model, the Golovin kernel and solution, and the log-spaced grid they use are
validation tools only, so they live in this file rather than in the package.
"""
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import ive

from fp_smol.grid import Grid, make_grid
from fp_smol.physics import stokes_settling_coefficient, air_density
from tpm_coalescence.kernel import (
    R_HALL,
    P_HALL,
    E_HALL,
    efficiency_hall,
    efficiency_unity,
    gravitational_kernel,
)
from tpm_coalescence.coalescence import CoalescenceOperator, droplet_volume


# ---------------------------------------------------------------------
# Validation tools: log grid, box model, Golovin kernel and exact solution
# ---------------------------------------------------------------------


def make_log_grid(r_min, r_max, Ncells):
    """
    Build a grid with cell faces log-spaced in radius, stored in x = r^2.

    Coalescence moves droplets across orders of magnitude in size, which
    a grid uniform in x resolves poorly. This grid has a constant ratio
    between neighboring face radii, and per-cell widths dx (an array).
    Used only for the box-model validation here: the Fokker-Planck
    solvers assume a uniform scalar dx.

    Parameters
    ----------
    r_min : float
        Minimum radius, meters. Must be > 0.
    r_max : float
        Maximum radius, meters.
    Ncells : int
        Number of cells.

    Returns
    -------
    Grid
        As fp_smol.grid.make_grid, except dx is an ndarray of shape (Ncells,).
    """
    if r_min <= 0:
        raise ValueError("r_min must be > 0 for a log-spaced grid.")
    if r_max <= r_min:
        raise ValueError("r_max must be > r_min.")
    if Ncells < 1:
        raise ValueError("Ncells must be >= 1.")

    xf = np.geomspace(r_min, r_max, Ncells + 1) ** 2
    xc = 0.5 * (xf[:-1] + xf[1:])
    dx = np.diff(xf)
    r_c = np.sqrt(xc)

    return Grid(xf=xf, xc=xc, dx=dx, r_c=r_c, Ncells=Ncells)


def golovin_kernel(r, b):
    """
    Golovin (sum) kernel K[i, j] = b (v_i + v_j), v = (4/3) pi r^3.

    Has an exact analytic solution (see golovin_solution below),
    used for validation.

    Parameters
    ----------
    r : ndarray, shape (Ncells,)
        Cell-center radii, meters.
    b : float
        Golovin constant, 1/s.

    Returns
    -------
    ndarray, shape (Ncells, Ncells)
        Kernel, m^3/s.
    """
    v = (4.0 / 3.0) * np.pi * np.asarray(r, dtype=float) ** 3
    return b * (v[:, None] + v[None, :])


@dataclass
class BoxModelResult:
    """
    Results of a coalescence-only box-model integration.

    Attributes
    ----------
    time : ndarray, shape (nt,)
        Output times, seconds.
    N : ndarray, shape (nt, Ncells)
        Number density in x = r^2 space at each output time.
    """

    time: np.ndarray
    N: np.ndarray


def run_box_model(op, N0, t_end, t_eval=None, rtol=1e-6):
    """
    Integrate dN/dt = coalescence only, with scipy's adaptive RK45.

    Parameters
    ----------
    op : CoalescenceOperator
    N0 : ndarray, shape (Ncells,)
        Initial number density in x = r^2 space.
    t_end : float
        Final time, seconds.
    t_eval : array_like, optional
        Output times. Defaults to [0, t_end].
    rtol : float
        Relative tolerance for the integrator.

    Returns
    -------
    BoxModelResult
    """
    N0 = np.asarray(N0, dtype=float)
    t_eval = np.asarray(t_eval if t_eval is not None else [0.0, t_end])

    # Integrate water per cell, y = N dx v, rather than N. N spans many
    # orders of magnitude between small and large drops, so an absolute
    # tolerance scaled to max(N) leaves the large-drop cells effectively
    # uncontrolled (spurious oscillations); water per cell is comparable
    # across sizes.
    w = op.grid.dx * op.v
    y0 = N0 * w
    atol = 1e-10 * np.max(np.abs(y0))

    sol = solve_ivp(lambda t, y: op.rate(y / w) * w, (0.0, t_end), y0,
                    t_eval=t_eval, method="RK45", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Box-model integration failed: {sol.message}")

    return BoxModelResult(time=sol.t, N=sol.y.T / w)


def total_number(N, grid):
    """Total number concentration sum(N dx), #/m^3."""
    return np.sum(N * grid.dx, axis=-1)


def total_volume(N, grid):
    """Total droplet volume per unit air volume sum(N dx v), m^3/m^3."""
    return np.sum(N * grid.dx * droplet_volume(grid.xc), axis=-1)


def golovin_solution(x, t, N0, v0, b):
    """
    Exact solution for the Golovin kernel K = b (u + v) with an
    exponential initial distribution n(v, 0) = (N0/v0) exp(-v/v0)
    (Golovin 1963; Scott 1968):

        n(v, t) = (N0/v0) (1 - tau) exp(-(1 + tau) X) I1(2 X sqrt(tau))
                  / (X sqrt(tau)),
        X = v/v0,  tau = 1 - exp(-b N0 v0 t)

    returned as a density in x = r^2 space, N(x) = n(v) dv/dx.

    Parameters
    ----------
    x : array_like
        Points in x = r^2 space, m^2.
    t : float
        Time, seconds.
    N0 : float
        Initial total number concentration, #/m^3.
    v0 : float
        Initial mean droplet volume, m^3.
    b : float
        Golovin constant, 1/s.

    Returns
    -------
    ndarray
        N(x, t), #/(m^3 m^2).
    """
    x = np.asarray(x, dtype=float)
    X = droplet_volume(x) / v0
    dv_dx = 2.0 * np.pi * np.sqrt(x)

    tau = 1.0 - np.exp(-b * N0 * v0 * t)
    if tau == 0.0:
        n_v = (N0 / v0) * np.exp(-X)
    else:
        s = np.sqrt(tau)
        z = 2.0 * X * s
        # exp(-(1+tau) X) I1(z) = ive(1, z) exp(z - (1+tau) X), with
        # z - (1+tau) X = -X (1 - s)^2, which stays bounded.
        n_v = (N0 / v0) * (1 - tau) * ive(1, z) * np.exp(-X * (1 - s) ** 2) / (X * s)

    return n_v * dv_dx


# Golovin validation case: 10 um mean-volume radius, 100 cm^-3,
# b = 1500 1/s (tau ~ 0.68 after 30 min)
N0_GOL = 1.0e8
V0_GOL = droplet_volume((10e-6) ** 2)
B_GOL = 1500.0


@pytest.fixture
def C_stk():
    return stokes_settling_coefficient(rho_air=air_density(288.0, 1.0e5))


@pytest.fixture
def golovin_setup():
    grid = make_grid(r_min=0.0, r_max=80e-6, Ncells=300)
    op = CoalescenceOperator(grid, golovin_kernel(grid.r_c, B_GOL))
    N0 = golovin_solution(grid.xc, 0.0, N0_GOL, V0_GOL, B_GOL)
    return grid, op, N0


def gaussian_dsd(grid, r_mean, r_std, n_total):
    """Gaussian-in-radius DSD as a density in x = r^2, normalized to n_total."""
    shape = np.exp(-0.5 * ((grid.r_c - r_mean) / r_std) ** 2)
    return n_total * shape / np.sum(shape * grid.dx)


# ---------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------


def test_hall_efficiency_reproduces_table_nodes():
    RR, PP = np.meshgrid(R_HALL, P_HALL, indexing="ij")
    R = RR * 1e-6
    assert np.allclose(efficiency_hall(R, PP * R), E_HALL)


def test_hall_efficiency_clamps_outside_table():
    # Beyond 300 um and below 5 um, CODT uses the edge rows
    assert efficiency_hall(400e-6, 200e-6) == pytest.approx(E_HALL[-1, 10])
    assert efficiency_hall(2e-6, 1e-6) == pytest.approx(E_HALL[0, 10])


def test_gravitational_kernel_symmetric_zero_diagonal(C_stk):
    r = np.linspace(2e-6, 100e-6, 50)
    K = gravitational_kernel(r, C_stk)
    assert np.allclose(K, K.T)
    assert np.all(np.diag(K) == 0.0)
    assert np.all(K >= 0.0)


def test_gravitational_kernel_hand_value(C_stk):
    # 20 um collector, 10 um collected: p = 0.5, E_Hall(20 um, 0.5) = 0.072
    K = gravitational_kernel(np.array([10e-6, 20e-6]), C_stk)
    expected = np.pi * (30e-6) ** 2 * C_stk * ((20e-6) ** 2 - (10e-6) ** 2) * 0.072
    assert K[0, 1] == pytest.approx(expected, rel=1e-12)


def test_gravitational_kernel_eta_and_custom_efficiency(C_stk):
    r = np.linspace(2e-6, 100e-6, 20)
    K_unity = gravitational_kernel(r, C_stk, efficiency="unity")
    K_func = gravitational_kernel(r, C_stk, efficiency=efficiency_unity)
    assert np.allclose(K_unity, K_func)
    assert np.allclose(gravitational_kernel(r, C_stk, eta=1.5), 1.5 * gravitational_kernel(r, C_stk))


def test_fall_speed_cap(C_stk):
    r = np.array([10e-6, 500e-6])
    K_capped = gravitational_kernel(r, C_stk, efficiency="unity", w_max=1.0)
    expected = np.pi * (510e-6) ** 2 * (1.0 - C_stk * (10e-6) ** 2)
    assert K_capped[0, 1] == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------
# Coalescence operator
# ---------------------------------------------------------------------


def test_zero_kernel_gives_zero_rate():
    grid = make_grid(r_min=0.0, r_max=50e-6, Ncells=40)
    op = CoalescenceOperator(grid, np.zeros((40, 40)))
    N = gaussian_dsd(grid, 10e-6, 2e-6, 1e8)
    assert np.all(op.rate(N) == 0.0)


def test_rate_conserves_volume(C_stk):
    grid = make_grid(r_min=0.0, r_max=100e-6, Ncells=200)
    op = CoalescenceOperator(grid, gravitational_kernel(grid.r_c, C_stk))
    N = gaussian_dsd(grid, 25e-6, 8e-6, 1e8)
    dV = np.sum(op.rate(N) * grid.dx * droplet_volume(grid.xc))
    loss_scale = np.sum(op.rate(N).clip(max=0) * grid.dx * droplet_volume(grid.xc))
    assert abs(dV) < 1e-12 * abs(loss_scale)


def test_jacobian_matches_finite_differences_on_log_grid(C_stk):
    # Per-cell dx (log grid) exercises the dx_m / dx_k factor in jacobian().
    # rate is linear in any single N_m (K is zero on the diagonal), so
    # central differences are exact up to roundoff.
    grid = make_log_grid(r_min=1e-6, r_max=100e-6, Ncells=40)
    op = CoalescenceOperator(grid, gravitational_kernel(grid.r_c, C_stk, efficiency="unity"))
    N = gaussian_dsd(grid, 15e-6, 5e-6, 1e8)
    J = op.jacobian(N)
    for m in range(grid.Ncells):
        h = 1e-3 * np.max(N * grid.dx) / grid.dx[m]
        e = np.zeros_like(N)
        e[m] = h
        fd = (op.rate(N + e) - op.rate(N - e)) / (2 * h)
        assert np.max(np.abs(J[:, m] - fd)) < 1e-8 * np.max(np.abs(J[:, m])) + 1e-30


def test_number_loss_equals_collision_rate(golovin_setup):
    # Each collision removes exactly one droplet (away from the last cell),
    # so dM0/dt = -(1/2) sum K_ij n_i n_j; for Golovin this is -b M0 M1.
    grid, op, N0 = golovin_setup
    dM0 = np.sum(op.rate(N0) * grid.dx)
    expected = -B_GOL * total_number(N0, grid) * total_volume(N0, grid)
    assert dM0 == pytest.approx(expected, rel=1e-6)


def test_golovin_matches_analytic(golovin_setup):
    grid, op, N0 = golovin_setup
    t_end = 1800.0
    res = run_box_model(op, N0, t_end, t_eval=[0.0, t_end])
    N_end = res.N[-1]
    N_exact = golovin_solution(grid.xc, t_end, N0_GOL, V0_GOL, B_GOL)

    # Water is conserved to round-off
    assert total_volume(N_end, grid) == pytest.approx(total_volume(N0, grid), rel=1e-12)

    # Number follows the exact decay N0 (1 - tau)
    tau = 1.0 - np.exp(-B_GOL * N0_GOL * V0_GOL * t_end)
    assert total_number(N_end, grid) / total_number(N0, grid) == pytest.approx(1 - tau, rel=1e-4)

    # Mass-weighted shape error vs the analytic solution
    w = droplet_volume(grid.xc)
    rel_L1 = np.sum(np.abs(N_end - N_exact) * w) / np.sum(N_exact * w)
    assert rel_L1 < 0.02


def test_golovin_matches_analytic_on_log_grid():
    grid = make_log_grid(r_min=1e-6, r_max=1e-3, Ncells=150)
    op = CoalescenceOperator(grid, golovin_kernel(grid.r_c, B_GOL))
    N0 = golovin_solution(grid.xc, 0.0, N0_GOL, V0_GOL, B_GOL)
    t_end = 3600.0
    N_end = run_box_model(op, N0, t_end, t_eval=[0.0, t_end]).N[-1]
    N_exact = golovin_solution(grid.xc, t_end, N0_GOL, V0_GOL, B_GOL)

    assert total_volume(N_end, grid) == pytest.approx(total_volume(N0, grid), rel=1e-12)
    w = droplet_volume(grid.xc)
    assert np.sum(np.abs(N_end - N_exact) * w) / np.sum(N_exact * w) < 0.05


def test_hall_box_model_standard_case(C_stk):
    # Berry-Reinhardt / Bott (1998) setup: exponential distribution, 10 um
    # mean-volume radius, 1 g/m^3. The rain mode (r > 40 um) is negligible
    # at 10 min and holds most of the water by 40 min.
    grid = make_log_grid(r_min=1e-6, r_max=3e-3, Ncells=150)
    op = CoalescenceOperator(grid, gravitational_kernel(grid.r_c, C_stk, w_max=10.0))
    v0 = droplet_volume((10e-6) ** 2)
    N0 = golovin_solution(grid.xc, 0.0, 1e-3 / (1000.0 * v0), v0, 1.0)

    times = np.array([0.0, 10.0, 20.0, 40.0]) * 60.0
    res = run_box_model(op, N0, times[-1], t_eval=times)
    M0 = total_number(res.N, grid)
    M1 = total_volume(res.N, grid)

    assert np.allclose(M1, M1[0], rtol=1e-10)
    assert np.all(np.diff(M0) < 0)
    assert np.min(res.N) > -1e-8 * np.max(N0)

    w = res.N * grid.dx * droplet_volume(grid.xc)
    rain = grid.r_c > 40e-6
    rain_fraction = w[:, rain].sum(axis=1) / w.sum(axis=1)
    assert rain_fraction[1] < 0.01
    assert rain_fraction[3] > 0.5

    # No spurious oscillations in the rain mode during the transition
    # (t = 20 min): water per cell stays non-negative.
    assert np.min(w) > -1e-8 * np.max(w)
