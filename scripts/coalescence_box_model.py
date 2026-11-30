"""
Coalescence-only box model: Golovin validation and a Hall-kernel run.

Both use a log-spaced grid (tpm_coalescence.grid_log.make_log_grid), since coalescence moves
water across orders of magnitude in droplet size.

Writes two figures to figures/:
  - golovin_validation.png : numerical vs analytic Golovin solution
  - hall_box_model.png     : Berry-Reinhardt / Bott (1998) case, Hall kernel
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from tpm_coalescence.grid_log import make_log_grid
from fp_smol.physics import stokes_settling_coefficient, air_density
from tpm_coalescence.kernel import gravitational_kernel, golovin_kernel
from tpm_coalescence.coalescence import (
    CoalescenceOperator,
    run_box_model,
    total_number,
    total_volume,
    droplet_volume,
    golovin_solution,
)

OUT = Path(__file__).resolve().parent.parent / "figures"


def mass_density_per_log_r(N, grid):
    """dM/dln r in g/m^3, from N in x = r^2 space (dx = 2 r^2 dln r)."""
    rho_w = 1000.0
    return N * 2 * grid.xc * droplet_volume(grid.xc) * rho_w * 1e3


def plot_evolution(grid, res, title, path, exact=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(res.time)))
    for t, N, c in zip(res.time, res.N, colors):
        label = f"t = {t / 60:.0f} min"
        if exact is None:
            ax.plot(grid.r_c * 1e6, mass_density_per_log_r(N, grid), "-", color=c, label=label)
        else:
            ax.plot(grid.r_c * 1e6, mass_density_per_log_r(exact(t), grid), "-", color=c, label=label)
            ax.plot(grid.r_c[::3] * 1e6, mass_density_per_log_r(N, grid)[::3], "o", ms=3, color=c)
    ax.set_xscale("log")
    ax.set_xlabel("radius r (µm)")
    ax.set_ylabel("dM/dln r (g m$^{-3}$)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def golovin_validation():
    N0, v0, b = 1.0e8, droplet_volume((10e-6) ** 2), 1500.0
    grid = make_log_grid(r_min=1e-6, r_max=1e-3, Ncells=150)
    op = CoalescenceOperator(grid, golovin_kernel(grid.r_c, b))

    times = np.array([0.0, 10.0, 30.0, 60.0]) * 60.0
    res = run_box_model(op, golovin_solution(grid.xc, 0.0, N0, v0, b), times[-1], t_eval=times)

    plot_evolution(grid, res, "Golovin kernel: analytic (lines) vs fp-smol (dots)",
                   OUT / "golovin_validation.png",
                   exact=lambda t: golovin_solution(grid.xc, t, N0, v0, b))

    drift = total_volume(res.N, grid) / total_volume(res.N[0], grid) - 1
    print(f"Golovin: max water drift = {np.max(np.abs(drift)):.1e}")


def hall_box_model():
    # Berry-Reinhardt / Bott (1998) setup: exponential distribution with
    # 10 um mean-volume radius and 1 g/m^3 liquid water. Stokes fall speed
    # capped at 10 m/s, as in CODT (wmax_collision).
    C_stk = stokes_settling_coefficient(rho_air=air_density(288.0, 1.0e5))
    grid = make_log_grid(r_min=1e-6, r_max=3e-3, Ncells=250)
    op = CoalescenceOperator(grid, gravitational_kernel(grid.r_c, C_stk, efficiency="hall", w_max=10.0))

    v0 = droplet_volume((10e-6) ** 2)
    N0 = golovin_solution(grid.xc, 0.0, 1e-3 / (1000.0 * v0), v0, 1.0)

    times = np.array([0.0, 10.0, 20.0, 25.0, 30.0, 40.0]) * 60.0
    res = run_box_model(op, N0, times[-1], t_eval=times)

    plot_evolution(grid, res, "Hall kernel, coalescence only (1 g m$^{-3}$, 10 µm)",
                   OUT / "hall_box_model.png")

    w = res.N * grid.dx * droplet_volume(grid.xc)
    rain = w[:, grid.r_c > 40e-6].sum(axis=1) / w.sum(axis=1)
    for t, m0, f in zip(times, total_number(res.N, grid), rain):
        print(f"Hall: t = {t / 60:4.0f} min  number = {m0 * 1e-6:7.2f} cm^-3  water in r > 40 um = {f:6.1%}")
    M1 = total_volume(res.N, grid)
    print(f"Hall: max water drift = {np.max(np.abs(M1 / M1[0] - 1)):.1e}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    golovin_validation()
    hall_box_model()
