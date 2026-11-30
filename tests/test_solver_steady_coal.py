import numpy as np
import pytest

from fp_smol.grid import make_grid
from fp_smol.physics import (
    xi1_func,
    kohler_params,
    drift_kohler,
    air_density,
    stokes_settling_coefficient,
)
from tpm_coalescence.kernel import gravitational_kernel
from tpm_coalescence.coalescence import CoalescenceOperator
from fp_smol.solver_steady import settling_loss_rate, solve_steady
from tpm_coalescence.solver_steady_coal import (
    coalescence_source,
    coalescence_jacobian,
    solve_steady_coalescence,
)


def _setup(Ncells=300, D_x_um4=1.0, Jinj=1e8, eta=1.0, efficiency="hall"):
    """Benchmark chamber case (as in test_solver_steady) on a coarse grid."""
    T, p, r_dry, s, h = 288.0, 1000e2, 0.065e-6, 0.0009, 1.0
    a_phys = 2 * xi1_func(T, p) / 1e12
    C_stk = stokes_settling_coefficient(rho_air=air_density(T, p))
    A_k, B_k = kohler_params(T, r_dry)
    grid = make_grid(r_min=r_dry / 2, r_max=30e-6, Ncells=Ncells)
    Ax_c = drift_kohler(a_phys, s, grid.xc, A_k, B_k)
    lam = settling_loss_rate(grid.xc, C_stk, h)
    op = CoalescenceOperator(grid, gravitational_kernel(grid.r_c, C_stk,
                                                        efficiency=efficiency, eta=eta))
    return grid, Ax_c, D_x_um4 * 1e-24, lam, Jinj, op


def test_zero_kernel_reproduces_linear_steady_solution():
    grid, Ax_c, D_x, lam, Jinj, op = _setup(eta=0.0)
    res = solve_steady_coalescence(grid, Ax_c, D_x, lam, Jinj, op)
    assert np.allclose(res.N, solve_steady(grid, Ax_c, D_x, lam, Jinj), rtol=1e-12, atol=0)
    assert res.iterations == 0


def test_jacobian_matches_finite_differences():
    grid, Ax_c, D_x, lam, Jinj, op = _setup(Ncells=60, efficiency="unity", eta=1e3)
    N = solve_steady(grid, Ax_c, D_x, lam, Jinj)
    Jac = coalescence_jacobian(op, N)
    # The source is linear in any single N_m (K is zero on the diagonal), so
    # central differences are exact up to roundoff for any step. The step is
    # scaled to max(N), not N_m: N spans ~40 decades and a step ~N_m in a
    # large-drop cell is lost in roundoff of the much larger source.
    h = 1e-3 * np.max(N)
    for m in range(grid.Ncells):
        e = np.zeros_like(N)
        e[m] = h
        fd = (coalescence_source(op, N + e) - coalescence_source(op, N - e)) / (2 * h)
        assert np.max(np.abs(Jac[:, m] - fd)) < 1e-10 * np.max(np.abs(Jac))


@pytest.mark.parametrize("eta", [1.0, 1e3])
def test_number_balance(eta):
    # Injected droplets leave by settling or by being consumed in a merge.
    grid, Ax_c, D_x, lam, Jinj, op = _setup(eta=eta, efficiency="unity")
    res = solve_steady_coalescence(grid, Ax_c, D_x, lam, Jinj, op)
    assert res.coalescence_number_loss > 0
    assert np.isclose(res.settling_loss + res.coalescence_number_loss, Jinj, rtol=1e-8)


def test_newton_converges_quadratically():
    # Hall kernel, eta = 10: about half the injected drops are consumed by
    # coalescence, a strongly nonlinear case.
    grid, Ax_c, D_x, lam, Jinj, op = _setup(eta=10.0, efficiency="hall")
    res = solve_steady_coalescence(grid, Ax_c, D_x, lam, Jinj, op, tol=1e-13)
    h = res.residual_history
    assert res.iterations <= 8
    # superlinear: each step reduces the residual by a larger factor than the last
    assert h[-1] < 1e-13
    ratios = [h[k + 1] / h[k] for k in range(len(h) - 1)]
    assert all(b < a for a, b in zip(ratios[1:-1], ratios[2:]))


def test_stronger_coalescence_removes_number_and_grows_drops():
    grid, Ax_c, D_x, lam, Jinj, op = _setup(eta=1e3, efficiency="unity")
    res = solve_steady_coalescence(grid, Ax_c, D_x, lam, Jinj, op)
    n_coal = np.sum(res.N) * grid.dx
    n_lin = np.sum(res.N_linear) * grid.dx
    assert n_coal < n_lin
    tail = grid.r_c > 15e-6
    assert np.sum(res.N[tail]) > np.sum(res.N_linear[tail])
    assert np.all(res.N > -1e-8 * np.max(res.N))
