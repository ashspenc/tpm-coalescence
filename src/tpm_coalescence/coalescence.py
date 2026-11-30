"""
Smoluchowski collision-coalescence on an fp-smol grid in x = r^2.

Works on any fp-smol grid: cell widths dx enter only elementwise, so dx
may be a scalar (the uniform grid of fp_smol.grid.make_grid, used by the
steady solver) or a per-cell array.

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
CoalescenceOperator.jacobian gives the exact derivative of the rate, for
Newton's method in the steady solver.
"""

import numpy as np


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

    def jacobian(self, N):
        """
        Exact Jacobian of rate(N) with respect to N.

        Differentiating the Smoluchowski sum with respect to n_m gives

            d(gain_k - loss_k)/dn_m = G[k, m] - delta_km sum_j K_kj n_j - n_k K_km,
            G[k, m] = sum_j K_mj n_j w_k(m, j),

        where G collects the merged droplets that one extra droplet in cell
        m creates in cell k. With n = N dx and rate = (gain - loss) / dx,
        d rate_k / dN_m = (d(gain_k - loss_k)/dn_m) dx_m / dx_k.

        Parameters
        ----------
        N : ndarray, shape (Ncells,)
            Number density in x = r^2 space, #/(m^3 m^2).

        Returns
        -------
        ndarray, shape (Ncells, Ncells)
            d rate_k / dN_m, 1/s. Dense: coalescence couples every pair of cells.
        """
        dx = self.grid.dx
        Ncells = self.grid.Ncells
        n = np.asarray(N, dtype=float) * dx

        # Pair (m, j) is flat index m*Ncells + j. Its contribution to G[k, m]
        # is K[m, j] n_j split between k = lo and k = hi as in rate().
        Kn_pair = (self.K * n[None, :]).ravel()
        col = np.repeat(np.arange(Ncells), Ncells)            # m for each flat pair
        G = (np.bincount(self._lo * Ncells + col, weights=Kn_pair * self._f_lo,
                         minlength=Ncells * Ncells)
             + np.bincount(self._hi * Ncells + col, weights=Kn_pair * self._f_hi,
                           minlength=Ncells * Ncells)).reshape(Ncells, Ncells)

        dS_dn = G - np.diag(self.K @ n) - n[:, None] * self.K
        dx = np.broadcast_to(dx, (Ncells,))
        return dS_dn * dx[None, :] / dx[:, None]
