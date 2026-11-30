import numpy as np

from fp_smol.grid import Grid


def make_log_grid(r_min, r_max, Ncells):
    """
    Build a grid with cell faces log-spaced in radius, stored in x = r^2.

    Coalescence moves droplets across orders of magnitude in size, which
    a grid uniform in x resolves poorly. This grid has a constant ratio
    between neighboring face radii, and per-cell widths dx (an array).
    It is for the coalescence operator and box model only: the
    Fokker-Planck solvers assume a uniform scalar dx.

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
