from jax import config
config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax.lax.linalg import tridiagonal_solve

parameter_names = [
    "log_Dx",     # turbulent diffusivity D_x            [um^4/s]
    "log_s",      # ambient supersaturation s            [-]
    "log_Jinj",   # injection flux J_inj                 [cm^-3 s^-1]
    "log_r_dry",  # NaCl dry radius (Kohler solute term) [um]
    "log_h",      # chamber height (settling loss)       [m]
]
n_params = len(parameter_names)

kwargs = dict(autodiff="jax")


def predict_record(params, record):
    """Return model prediction for a single record.

    FP-Smol steady Fokker-Planck model in x = r^2 (units um, s, cm^-3):

        dJ/dx + lambda(x) N = 0,  J = A_x N - D_x dN/dx,
        A_x = a (s - s_eq(r)),    lambda = (C_stk / h) x,

    with injection flux J_inj at the left face and zero flux at the right,
    solved with the Scharfetter-Gummel finite-volume scheme (JAX port of
    fp-smol examples/dx_estimation/core.py). Model cells are summed into instrument
    bins ~1 um wide from 1 to 20 um, giving expected counts mu = V * dx * sum(N).

    Args:
        params: 1-D array of parameter values (length n_params).
        record: dict with the fields defined in your statistical configuration:
            T [K], p [Pa], V [cm^3], r_det [um].

    Returns:
        1-D array of 2*sqrt(mu) in the bins entirely above r_det, comparable
        to 2*sqrt(observed counts) in the dataset.
    """
    mu = expected_counts(params, record)[observed_bins(record)]
    return 2.0 * jnp.sqrt(mu)


# ---------------------------------------------------------------------
# Helpers used by predict_record
# ---------------------------------------------------------------------

# Fixed grid and binning: array shapes must not depend on params or record.
N_CELLS = 8000
R_MIN = 0.0325          # um; = r_dry/2 for the benchmark r_dry = 0.065 um
R_MAX = 30.0            # um

XF = np.linspace(R_MIN**2, R_MAX**2, N_CELLS + 1)   # cell faces, um^2
XC = 0.5 * (XF[:-1] + XF[1:])                       # cell centres, um^2
DX = XF[1] - XF[0]

# Instrument bins: ~1 um wide in radius from 1 to 20 um. Each edge is snapped
# to the nearest face of the 2000-cell grid of full_coal.py (every 4th face
# here), so both models have identical bins. Must match nominal.py.
R_EDGES_TARGET = np.arange(1.0, 21.0)               # um
_coarse = np.ceil((R_EDGES_TARGET**2 - R_MIN**2) / (R_MAX**2 - R_MIN**2) * 2000).astype(int)
BIN_FACES = _coarse * (N_CELLS // 2000)             # face index of each bin edge
BIN_EDGES_R = np.sqrt(XF[BIN_FACES])                # bin edges, um
BIN_CENTERS_R = 0.5 * (BIN_EDGES_R[:-1] + BIN_EDGES_R[1:])
K_BINS = len(BIN_FACES) - 1
# bin index + 1 of each cell; 0 below the first bin, K_BINS + 1 above the last
_CELL_BIN = np.searchsorted(BIN_FACES, np.arange(N_CELLS), side="right")
_CELL_BIN = np.where(_CELL_BIN > K_BINS, K_BINS + 1, _CELL_BIN)

_XC = jnp.asarray(XC)
_R = jnp.sqrt(_XC)

# Fixed physical constants (NaCl solute, water, air)
SIGMA_W, M_W, R_GAS, RHO_W = 0.075, 18e-3, 8.314, 1000.0
RHO_S, M_S, NU_S = 2160.0, 58.5e-3, 2.0
MU_AIR, G = 1.8e-5, 9.81


def observed_bins(record):
    """Indices of bins entirely above the detection limit (static, numpy)."""
    return np.nonzero(BIN_EDGES_R[:-1] >= float(record.get("r_det", 0.0)))[0]


def _esat_Pa(T):
    return 100.0 * 10.0 ** (23.832241 - 5.02808 * jnp.log10(T)
                            - 1.3816e-7 * 10.0 ** (11.344 - 0.0303998 * T)
                            + 8.1328e-3 * 10.0 ** (3.49149 - 1302.8844 / T)
                            - 2949.076 / T)


def _growth_coefficient(T, p):
    """xi in um^2/s, dr/dt = xi (S-1)/r."""
    T0, Lv, Rv = 273.15, 2.5e6, 461.5
    K = 7.7e-5 * (T - T0) + 0.02399
    Dv = (1.57e-7 * (T - T0) + 2.211e-5) * 1e5 / p
    return 1e12 / (RHO_W * ((Lv / (Rv * T)) * Lv / (K * T) + Rv * T / (_esat_Pa(T) * Dv)))


def _bernoulli(z):
    """B(z) = z/(e^z - 1), smooth to high order, NaN-free gradients."""
    small = jnp.abs(z) < 0.1
    zs = jnp.where(small, z, 0.0)
    series = 1 - zs / 2 + zs**2 / 12 - zs**4 / 720 + zs**6 / 30240
    zp = jnp.where(z >= 0.1, z, 1.0)
    pos = zp * jnp.exp(-zp) / (-jnp.expm1(-zp))
    zn = jnp.where(z <= -0.1, z, -1.0)
    neg = zn / jnp.expm1(zn)
    return jnp.where(small, series, jnp.where(z > 0, pos, neg))


def solve_N(params, record):
    """Steady number density N at the cell centres, cm^-3 um^-2."""
    Dx, s, Jinj, r_dry, h = (jnp.exp(params[i]) for i in range(5))
    T, p = record["T"], record["p"]

    a = 2.0 * _growth_coefficient(T, p)                              # um^2/s in x-space
    A_k = 2 * SIGMA_W * M_W / (RHO_W * R_GAS * T) * 1e6                # um
    m_s = (4 / 3) * jnp.pi * (r_dry * 1e-6) ** 3 * RHO_S               # kg
    B_k = 3 * NU_S * m_s * M_W / (4 * jnp.pi * RHO_W * M_S) * 1e18     # um^3
    rho_air = p / (287.0 * T)
    C_stk = 2 * (RHO_W - rho_air) * G / (9 * MU_AIR)                   # 1/(m s)

    drift = a * (s - (A_k / _R - B_k / _R**3))
    drift_face = 0.5 * (drift[:-1] + drift[1:])
    lam = C_stk * 1e-12 / h * _XC                                      # 1/s

    Pe = drift_face * DX / Dx
    alpha = (Dx / DX) * _bernoulli(-Pe)
    beta = -(Dx / DX) * _bernoulli(Pe)

    main = lam * DX
    main = main.at[:-1].add(alpha).at[1:].add(-beta)
    lower = jnp.concatenate([jnp.zeros(1), -alpha])
    upper = jnp.concatenate([beta, jnp.zeros(1)])
    b = jnp.zeros((N_CELLS, 1)).at[0, 0].set(Jinj)
    return tridiagonal_solve(lower, main, upper, b)[:, 0]


def expected_counts(params, record):
    """Expected counts in all K bins: mu = V * dx * sum of N over each bin."""
    N = solve_N(params, record)
    # Direct per-bin sums (not differences of a cumulative sum, which loses
    # all precision in the near-empty large-radius bins).
    return record["V"] * DX * jnp.zeros(K_BINS + 2).at[_CELL_BIN].add(N)[1:-1]
