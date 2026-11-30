"""
Smoluchowski collision-coalescence on an fp-smol grid in x = r^2.

Works on both the uniform grid (grid.make_grid) and the log-spaced grid
(grid.make_log_grid, recommended for coalescence), since cell widths dx
enter only elementwise.

With n_i = N_i * dx the number concentration in cell i (#/m^3), the
discrete Smoluchowski equation is

    dn_k/dt = sum_{i,j} (1/2) K_ij n_i n_j * w_k(i, j)  -  n_k sum_j K_kj n_j

where w_k(i, j) is the fraction of the merged droplet from pair (i, j)
assigned to cell k. The merged volume v_i + v_j generally falls between
two cell centers, so it is split between the bracketing cells k and k+1
with fractions chosen to conserve both number and volume (two-moment
splitting, as in Jacobson's volume-splitting scheme). Merged droplets
beyond the last cell center are put in the last cell with a fraction
that conserves volume only, so total water is conserved exactly but
number is not, for those pairs.

The grid is fixed, so the target cells and fractions are precomputed
once. Each rate evaluation is then O(Ncells^2) array arithmetic.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ive


def droplet_volume(x):
    """Droplet volume v = (4/3) pi r^3 at x = r^2, m^3."""
    return (4.0 / 3.0) * np.pi * np.asarray(x, dtype=float) ** 1.5


class CoalescenceOperator:
    """
    Precomputed Smoluchowski coalescence operator for a fixed grid and
    kernel.

    Parameters
    ----------
    grid : Grid
        fp-smol grid in x = r^2; dx may be a scalar or per-cell array.
    K : ndarray, shape (Ncells, Ncells)
        Symmetric collision kernel at cell centers, m^3/s
        (see kernel.gravitational_kernel).
    """

    def __init__(self, grid, K):
        K = np.asarray(K, dtype=float)
        Ncells = grid.Ncells
        if K.shape != (Ncells, Ncells):
            raise ValueError("K must have shape (Ncells, Ncells).")

        self.grid = grid
        self.K = K
        self.v = droplet_volume(grid.xc)

        v = self.v
        v_new = (v[:, None] + v[None, :]).ravel()

        # Lower bracketing cell: v[k] <= v_new < v[k+1]
        k = np.searchsorted(v, v_new, side="right") - 1
        inside = k < Ncells - 1

        lo = np.where(inside, k, Ncells - 1)
        hi = np.where(inside, k + 1, Ncells - 1)

        f_hi = np.zeros_like(v_new)
        f_hi[inside] = (v_new[inside] - v[k[inside]]) / (v[k[inside] + 1] - v[k[inside]])
        f_lo = np.where(inside, 1.0 - f_hi, v_new / v[-1])

        self._lo = lo
        self._hi = hi
        self._f_lo = f_lo
        self._f_hi = f_hi
        self._K_half = 0.5 * K.ravel()

    def rate(self, N):
        """
        Coalescence tendency dN/dt at each cell.

        Parameters
        ----------
        N : ndarray, shape (Ncells,)
            Number density in x = r^2 space, #/(m^3 m^2), as in the
            fp-smol solvers.

        Returns
        -------
        ndarray, shape (Ncells,)
            dN/dt from coalescence, same units as N per second.
        """
        dx = self.grid.dx
        Ncells = self.grid.Ncells
        n = np.asarray(N, dtype=float) * dx

        # Collision rate of each ordered pair, halved so each unordered
        # pair is counted once overall.
        P = self._K_half * np.outer(n, n).ravel()

        gain = (np.bincount(self._lo, weights=P * self._f_lo, minlength=Ncells)
                + np.bincount(self._hi, weights=P * self._f_hi, minlength=Ncells))
        loss = n * (self.K @ n)

        return (gain - loss) / dx


# ---------------------------------------------------------------------
# Box model (coalescence only)
# ---------------------------------------------------------------------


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


# ---------------------------------------------------------------------
# Golovin analytic solution (validation)
# ---------------------------------------------------------------------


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
