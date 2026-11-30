"""
Steady Fokker-Planck + Smoluchowski coalescence (steady FP-Smol).

Adds the coalescence operator to the steady finite-volume problem of
solver_steady. The steady equation is

    dJ/dx + lambda(x) N(x) = C[N](x)

with C the Smoluchowski tendency (coalescence.CoalescenceOperator). In
cell-integrated form, with A N = b the linear system of solver_steady and
n = N dx the number concentration in each cell,

    F(N) = A N - b - (gain(n) - loss(n)) = 0

where gain/loss are the cell-integrated coalescence gain and loss rates,
#/(m^3 s). F is quadratic in N, so it is solved by Newton's method with
the exact Jacobian

    dF/dN = A - (G - diag(K n) - diag(n) K) dx,
    G[k, m] = sum_j K[m, j] n_j W_k(m, j),

where W_k(i, j) is the fraction of the merged droplet (i, j) assigned to
cell k. The Jacobian is dense (coalescence couples every pair of cells),
so this is meant for grids of a few thousand cells.

Conservation at the solution: every injected droplet either settles out
or is consumed by a coalescence, so

    sum(lambda N dx) + sum(loss - gain) = Jinj

up to the (volume-only) handling of merges beyond the last cell.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
from scipy.sparse import diags

from fp_smol.solver_steady import _build_diagonals, solve_steady


@dataclass
class SteadyCoalescenceResult:
    """
    Attributes
    ----------
    N : ndarray, shape (Ncells,)
        Steady number density in x = r^2 space, #/(m^3 m^2).
    N_linear : ndarray, shape (Ncells,)
        Steady solution without coalescence (the Newton starting point).
    iterations : int
        Newton iterations taken.
    residual_history : list of float
        Relative residual ||F|| / ||b|| after each iteration (and initially).
    settling_loss : float
        sum(lambda N dx), #/(m^3 s).
    coalescence_number_loss : float
        sum(loss - gain), droplets removed by coalescence, #/(m^3 s).
    """

    N: np.ndarray
    N_linear: np.ndarray
    iterations: int
    residual_history: list
    settling_loss: float
    coalescence_number_loss: float


def coalescence_source(op, N):
    """Cell-integrated coalescence source gain - loss, #/(m^3 s)."""
    return op.rate(N) * op.grid.dx


def coalescence_jacobian(op, N):
    """
    Jacobian of the cell-integrated coalescence source with respect to N.

    Returns
    -------
    ndarray, shape (Ncells, Ncells)
        d(gain_k - loss_k)/dN_m.
    """
    Ncells = op.grid.Ncells
    dx = op.grid.dx
    n = np.asarray(N, dtype=float) * dx

    # G[k, m] = sum_j K[m, j] n_j W_k(m, j); pair (m, j) is flat index m*Ncells + j
    Kn_pair = (op.K * n[None, :]).ravel()
    col = np.repeat(np.arange(Ncells), Ncells)            # m for each flat pair
    G = (np.bincount(op._lo * Ncells + col, weights=Kn_pair * op._f_lo,
                     minlength=Ncells * Ncells)
         + np.bincount(op._hi * Ncells + col, weights=Kn_pair * op._f_hi,
                       minlength=Ncells * Ncells)).reshape(Ncells, Ncells)

    dS_dn = G - np.diag(op.K @ n) - n[:, None] * op.K
    return dS_dn * dx                                     # chain rule, n_m = N_m dx


def solve_steady_coalescence(grid, Ax_c, D_x, lam, Jinj, op,
                             tol=1e-10, max_iter=50, N0=None):
    """
    Solve the steady FP + coalescence problem by Newton's method.

    Parameters
    ----------
    grid : Grid
        Uniform grid (scalar dx), as for solver_steady.
    Ax_c, D_x, lam, Jinj
        As for solver_steady.solve_steady.
    op : CoalescenceOperator
        Built on the same grid.
    tol : float
        Stop when ||F|| / ||b|| < tol.
    max_iter : int
        Maximum Newton iterations.
    N0 : ndarray, optional
        Starting guess. Defaults to the solution without coalescence.

    Returns
    -------
    SteadyCoalescenceResult
    """
    if np.ndim(grid.dx) != 0:
        raise ValueError("The steady FP solver needs a uniform grid (scalar dx).")
    if op.grid.Ncells != grid.Ncells:
        raise ValueError("Coalescence operator and grid have different sizes.")

    main, lower, upper, b = _build_diagonals(grid, Ax_c, D_x, lam, Jinj)
    A = diags([lower[1:], main, upper[:-1]], offsets=[-1, 0, 1]).toarray()

    N_linear = solve_steady(grid, Ax_c, D_x, lam, Jinj)
    N = N_linear.copy() if N0 is None else np.asarray(N0, dtype=float).copy()

    def residual(N):
        return A @ N - b - coalescence_source(op, N)

    scale = np.linalg.norm(b)
    F = residual(N)
    history = [np.linalg.norm(F) / scale]
    it = 0
    while history[-1] > tol and it < max_iter:
        Jac = A - coalescence_jacobian(op, N)
        step = la.solve(Jac, -F)
        # Backtrack if the full step increases the residual
        t = 1.0
        while True:
            F_new = residual(N + t * step)
            if np.linalg.norm(F_new) < np.linalg.norm(F) or t < 1e-4:
                break
            t *= 0.5
        N = N + t * step
        F = F_new
        history.append(np.linalg.norm(F) / scale)
        it += 1

    if history[-1] > tol:
        raise RuntimeError(f"Newton did not converge: residual {history[-1]:.2e} "
                           f"after {it} iterations.")

    S = coalescence_source(op, N)
    return SteadyCoalescenceResult(
        N=N,
        N_linear=N_linear,
        iterations=it,
        residual_history=history,
        settling_loss=float(np.sum(lam * N) * grid.dx),
        coalescence_number_loss=float(-np.sum(S)),
    )
