"""
Collision kernels for Smoluchowski coalescence on the fp-smol grid.

The gravitational collection kernel for a collector of radius R and a
collected droplet of radius r is

    K(R, r) = eta * pi (R + r)^2 |V(R) - V(r)| E(R, r)

with Stokes fall speed V = C_stk * r^2 (the same law fp-smol uses for
settling) and collection efficiency E. E can be the Hall (1980) table as
used in CODT, unity (pure geometric sweep-out), or any user-supplied
function E(R, r). The multiplier eta scales the whole kernel.

The Golovin (sum) kernel K = b (v_i + v_j) is included for validation,
since it has an exact analytic solution.
"""

import numpy as np

# ---------------------------------------------------------------------
# Hall (1980) collection efficiency table
# ---------------------------------------------------------------------

# Hall (1980), corrected by SKK (2009, 2017, 2018), as tabulated in
# CODT/cloudy-odt/src/collection_efficiency.f90.

# Collector radii, um
R_HALL = np.array([5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0,
                   100.0, 150.0, 200.0, 300.0])

# Size ratios p = r/R
P_HALL = np.linspace(0.0, 1.0, 21)

# E_HALL[iR, ip]: rows = collector radius, columns = size ratio.
# The R = 5 um row is copied from R = 10 um (SKK 2018).
E_HALL = np.array([
    [0.0001, 0.0001, 0.0001, 0.0001, 0.014, 0.017, 0.019, 0.022, 0.027, 0.03, 0.033, 0.035, 0.037, 0.038, 0.038, 0.037, 0.036, 0.035, 0.032, 0.029, 0.027],  # R = 5 um
    [0.0001, 0.0001, 0.0001, 0.0001, 0.014, 0.017, 0.019, 0.022, 0.027, 0.03, 0.033, 0.035, 0.037, 0.038, 0.038, 0.037, 0.036, 0.035, 0.032, 0.029, 0.027],  # R = 10 um
    [0.0001, 0.0001, 0.0001, 0.005, 0.016, 0.022, 0.03, 0.043, 0.052, 0.064, 0.072, 0.079, 0.082, 0.08, 0.076, 0.067, 0.057, 0.048, 0.04, 0.033, 0.027],  # R = 20 um
    [0.0001, 0.0001, 0.002, 0.02, 0.04, 0.085, 0.17, 0.27, 0.4, 0.5, 0.55, 0.58, 0.59, 0.58, 0.54, 0.51, 0.49, 0.47, 0.45, 0.47, 0.52],  # R = 30 um
    [0.001, 0.001, 0.07, 0.28, 0.5, 0.62, 0.68, 0.74, 0.78, 0.8, 0.8, 0.8, 0.78, 0.77, 0.76, 0.77, 0.77, 0.78, 0.79, 0.95, 1.4],  # R = 40 um
    [0.005, 0.005, 0.4, 0.6, 0.7, 0.78, 0.83, 0.86, 0.88, 0.9, 0.9, 0.9, 0.9, 0.89, 0.88, 0.88, 0.89, 0.92, 1.01, 1.3, 2.3],  # R = 50 um
    [0.05, 0.05, 0.43, 0.64, 0.77, 0.84, 0.87, 0.89, 0.9, 0.91, 0.91, 0.91, 0.91, 0.91, 0.92, 0.93, 0.95, 1.0, 1.03, 1.7, 3.0],  # R = 60 um
    [0.2, 0.2, 0.58, 0.75, 0.84, 0.88, 0.9, 0.92, 0.94, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.97, 1.0, 1.02, 1.04, 2.3, 4.0],  # R = 70 um
    [0.5, 0.5, 0.79, 0.91, 0.95, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # R = 100 um
    [0.77, 0.77, 0.93, 0.97, 0.97, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # R = 150 um
    [0.87, 0.87, 0.96, 0.98, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # R = 200 um
    [0.97, 0.97, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # R = 300 um
])


def efficiency_hall(R, r):
    """
    Hall (1980) collection efficiency, computed exactly as CODT does.

    Bilinear interpolation of E_HALL in (collector radius, size ratio),
    linear in R (not log R). Inputs outside the table are clamped to its
    edges; the result is floored at 0 but not capped at 1.

    Parameters
    ----------
    R : float or array_like
        Collector (larger) radius, meters.
    r : float or array_like
        Collected (smaller) radius, meters.

    Returns
    -------
    ndarray
        Collection efficiency E (dimensionless).
    """
    R = np.asarray(R, dtype=float)
    r = np.asarray(r, dtype=float)

    R_um = np.clip(R * 1e6, R_HALL[0], R_HALL[-1])
    p = np.clip(r / np.maximum(R, 1e-30), P_HALL[0], P_HALL[-1])

    ix = np.clip(np.searchsorted(R_HALL, R_um) - 1, 0, len(R_HALL) - 2)
    iy = np.clip(np.searchsorted(P_HALL, p) - 1, 0, len(P_HALL) - 2)

    t = (R_um - R_HALL[ix]) / (R_HALL[ix + 1] - R_HALL[ix])
    u = (p - P_HALL[iy]) / (P_HALL[iy + 1] - P_HALL[iy])

    E = ((1 - t) * (1 - u) * E_HALL[ix, iy]
         + t * (1 - u) * E_HALL[ix + 1, iy]
         + (1 - t) * u * E_HALL[ix, iy + 1]
         + t * u * E_HALL[ix + 1, iy + 1])

    return np.maximum(E, 0.0)


def efficiency_unity(R, r):
    """Unit collection efficiency (geometric sweep-out), same shape as R."""
    return np.ones_like(np.asarray(R, dtype=float) * np.asarray(r, dtype=float))


EFFICIENCIES = {
    "hall": efficiency_hall,
    "unity": efficiency_unity,
}


# ---------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------


def stokes_fall_speed(r, C_stk, w_max=None):
    """
    Stokes terminal fall speed V = C_stk * r^2, optionally capped.

    Parameters
    ----------
    r : array_like
        Droplet radius, meters.
    C_stk : float
        Stokes settling coefficient, 1/(m s)
        (see physics.stokes_settling_coefficient).
    w_max : float, optional
        Cap on the fall speed, m/s (CODT's wmax_collision, default 10 m/s
        there). None means no cap.

    Returns
    -------
    ndarray
        Fall speed, m/s.
    """
    V = C_stk * np.asarray(r, dtype=float) ** 2
    if w_max is not None:
        V = np.minimum(V, w_max)
    return V


def gravitational_kernel(r, C_stk, efficiency="hall", eta=1.0, w_max=None):
    """
    Gravitational collection kernel K[i, j] between all pairs of radii.

        K[i, j] = eta * pi (r_i + r_j)^2 |V_i - V_j| E(R, r),
        R = max(r_i, r_j), r = min(r_i, r_j)

    Parameters
    ----------
    r : ndarray, shape (Ncells,)
        Cell-center radii, meters (grid.r_c).
    C_stk : float
        Stokes settling coefficient, 1/(m s).
    efficiency : str or callable
        'hall', 'unity', or a function E(R, r) taking collector and
        collected radii in meters and returning E elementwise.
    eta : float
        Overall kernel multiplier.
    w_max : float, optional
        Fall-speed cap, m/s.

    Returns
    -------
    ndarray, shape (Ncells, Ncells)
        Symmetric kernel, m^3/s. Zero on the diagonal.
    """
    r = np.asarray(r, dtype=float)
    E_func = EFFICIENCIES[efficiency] if isinstance(efficiency, str) else efficiency

    ri = r[:, None]
    rj = r[None, :]
    V = stokes_fall_speed(r, C_stk, w_max)

    R_big = np.maximum(ri, rj)
    r_small = np.minimum(ri, rj)

    geometric = np.pi * (ri + rj) ** 2
    rel_speed = np.abs(V[:, None] - V[None, :])

    return eta * geometric * rel_speed * E_func(R_big, r_small)


def golovin_kernel(r, b):
    """
    Golovin (sum) kernel K[i, j] = b (v_i + v_j), v = (4/3) pi r^3.

    Has an exact analytic solution (see coalescence.golovin_solution),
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
