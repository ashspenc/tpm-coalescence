from jax import config
config.update("jax_enable_x64", True)

import jax
import jax.numpy as jnp
import numpy as np
from jax.lax.linalg import tridiagonal_solve

parameter_names = [
    "log_Dx",     # turbulent diffusivity D_x            [um^4/s]
    "log_s",      # ambient supersaturation s            [-]
    "log_Jinj",   # injection flux J_inj                 [cm^-3 s^-1]
    "log_r_dry",  # NaCl dry radius (Kohler solute term) [um]
    "log_h",      # chamber height (settling loss)       [m]
    "log_eta",    # coalescence kernel multiplier eta    [-]
]
n_params = len(parameter_names)

kwargs = dict(autodiff="jax")


def predict_record(params, record):
    """Return model prediction for a single record.

    Steady FP-Smol with coalescence (units um, s, cm^-3): the steady
    Fokker-Planck problem (condensation, turbulent diffusion, settling,
    injection) plus the Smoluchowski collision term with the gravitational
    Hall kernel (as in CODT and tpm_coalescence.kernel), scaled by eta:

        dJ/dx + lambda(x) N = C_eta[N](x)

    Solved by Newton's method from the no-coalescence solution; derivatives
    use the implicit function theorem at the converged solution (exact, and
    differentiable again for MBAM's second derivatives). eta -> 0
    (log_eta -> -inf) removes coalescence.

    Args:
        params: 1-D array of parameter values (length n_params).
        record: dict with the fields defined in your statistical configuration:
            T [K], p [Pa], V [cm^3], r_det [um].

    Returns:
        1-D array of 2*sqrt(mu) in the bins entirely above r_det, comparable
        to 2*sqrt(observed counts) in the dataset.
    """
    mu = expected_counts(params, record)[observed_bins(record)]
    return 2.0 * jnp.sqrt(jnp.maximum(mu, 1e-300))


# ---------------------------------------------------------------------
# Helpers used by predict_record
# ---------------------------------------------------------------------

# Fixed grid and binning. 2000 cells: the collision term couples every pair
# of cells, O(N_CELLS^2). 2000 cells reproduce 8000-cell results to <0.1%
# for D_x >= 1 um^4/s (0.5% at D_x = 0.01).
N_CELLS = 2000
R_MIN = 0.0325          # um
R_MAX = 30.0            # um

XF = np.linspace(R_MIN**2, R_MAX**2, N_CELLS + 1)   # cell faces, um^2
XC = 0.5 * (XF[:-1] + XF[1:])                       # cell centres, um^2
DX = XF[1] - XF[0]
R_C = np.sqrt(XC)

# Instrument bins: ~1 um wide in radius from 1 to 20 um, edges snapped up to
# faces of this grid. Must match plot_record in statistical_configuration.py.
R_EDGES_TARGET = np.arange(1.0, 21.0)               # um
BIN_FACES = np.ceil((R_EDGES_TARGET**2 - R_MIN**2) / (R_MAX**2 - R_MIN**2) * 2000).astype(int)
BIN_EDGES_R = np.sqrt(XF[BIN_FACES])                # bin edges, um
BIN_CENTERS_R = 0.5 * (BIN_EDGES_R[:-1] + BIN_EDGES_R[1:])
K_BINS = len(BIN_FACES) - 1
# bin index + 1 of each cell; 0 below the first bin, K_BINS + 1 above the last
_CELL_BIN = np.searchsorted(BIN_FACES, np.arange(N_CELLS), side="right")
_CELL_BIN = np.where(_CELL_BIN > K_BINS, K_BINS + 1, _CELL_BIN)

_XC = jnp.asarray(XC)
_R = jnp.asarray(R_C)

SIGMA_W, M_W, R_GAS, RHO_W = 0.075, 18e-3, 8.314, 1000.0
RHO_S, M_S, NU_S = 2160.0, 58.5e-3, 2.0
MU_AIR, G = 1.8e-5, 9.81

NEWTON_TOL = 1e-11      # relative residual ||F|| / J_inj
NEWTON_MAX_ITER = 40


def observed_bins(record):
    """Indices of bins entirely above the detection limit (static, numpy)."""
    return np.nonzero(BIN_EDGES_R[:-1] >= float(record.get("r_det", 0.0)))[0]


# --- Hall (1980) collection efficiency, as in CODT and tpm_coalescence.kernel
R_HALL = np.array([5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0,
                   100.0, 150.0, 200.0, 300.0])
P_HALL = np.linspace(0.0, 1.0, 21)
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


def _efficiency_hall(R_um, r_um):
    """Bilinear Hall efficiency, exactly as tpm_coalescence.kernel.efficiency_hall."""
    Rc = np.clip(R_um, R_HALL[0], R_HALL[-1])
    p = np.clip(r_um / np.maximum(R_um, 1e-30), P_HALL[0], P_HALL[-1])
    ix = np.clip(np.searchsorted(R_HALL, Rc) - 1, 0, len(R_HALL) - 2)
    iy = np.clip(np.searchsorted(P_HALL, p) - 1, 0, len(P_HALL) - 2)
    t = (Rc - R_HALL[ix]) / (R_HALL[ix + 1] - R_HALL[ix])
    u = (p - P_HALL[iy]) / (P_HALL[iy + 1] - P_HALL[iy])
    E = ((1 - t) * (1 - u) * E_HALL[ix, iy] + t * (1 - u) * E_HALL[ix + 1, iy]
         + (1 - t) * u * E_HALL[ix, iy + 1] + t * u * E_HALL[ix + 1, iy + 1])
    return np.maximum(E, 0.0)


# Kernel shape on the fixed grid, without the record-dependent fall-speed
# coefficient: K = eta * C_stk * pi (ri+rj)^2 |ri^2 - rj^2| E, in cm^3/s
# per unit C_stk [1/(m s)].
_ri, _rj = R_C[:, None], R_C[None, :]
_E = _efficiency_hall(np.maximum(_ri, _rj), np.minimum(_ri, _rj))
_K_SHAPE = jnp.asarray(np.pi * ((_ri + _rj) * 1e-6) ** 2
                       * np.abs(_ri**2 - _rj**2) * 1e-12 * _E * 1e6)

# Merge targets: the merged volume v_i + v_j is split between the bracketing
# cells lo/hi conserving number and volume; beyond the last cell centre it
# goes to the last cell conserving volume only (tpm_coalescence.coalescence).
_v = XC**1.5
_v_new = (_v[:, None] + _v[None, :]).ravel()
_k = np.searchsorted(_v, _v_new, side="right") - 1
_inside = _k < N_CELLS - 1
_LO = np.where(_inside, _k, N_CELLS - 1)
_HI = np.where(_inside, _k + 1, N_CELLS - 1)
_f_hi = np.zeros_like(_v_new)
_f_hi[_inside] = (_v_new[_inside] - _v[_k[_inside]]) / (_v[_k[_inside] + 1] - _v[_k[_inside]])
_F_LO = jnp.asarray(np.where(_inside, 1.0 - _f_hi, _v_new / _v[-1]))
_F_HI = jnp.asarray(_f_hi)
_COL = jnp.asarray(np.repeat(np.arange(N_CELLS), N_CELLS))
_LO_FLAT = jnp.asarray(_LO * N_CELLS) + _COL
_HI_FLAT = jnp.asarray(_HI * N_CELLS) + _COL
_LO, _HI = jnp.asarray(_LO), jnp.asarray(_HI)
del _ri, _rj, _E, _v, _v_new, _k, _inside, _f_hi


def _esat_Pa(T):
    return 100.0 * 10.0 ** (23.832241 - 5.02808 * jnp.log10(T)
                            - 1.3816e-7 * 10.0 ** (11.344 - 0.0303998 * T)
                            + 8.1328e-3 * 10.0 ** (3.49149 - 1302.8844 / T)
                            - 2949.076 / T)


def _growth_coefficient(T, p):
    T0, Lv, Rv = 273.15, 2.5e6, 461.5
    K = 7.7e-5 * (T - T0) + 0.02399
    Dv = (1.57e-7 * (T - T0) + 2.211e-5) * 1e5 / p
    return 1e12 / (RHO_W * ((Lv / (Rv * T)) * Lv / (K * T) + Rv * T / (_esat_Pa(T) * Dv)))


def _bernoulli(z):
    small = jnp.abs(z) < 0.1
    zs = jnp.where(small, z, 0.0)
    series = 1 - zs / 2 + zs**2 / 12 - zs**4 / 720 + zs**6 / 30240
    zp = jnp.where(z >= 0.1, z, 1.0)
    pos = zp * jnp.exp(-zp) / (-jnp.expm1(-zp))
    zn = jnp.where(z <= -0.1, z, -1.0)
    neg = zn / jnp.expm1(zn)
    return jnp.where(small, series, jnp.where(z > 0, pos, neg))


def _operators(params, cond):
    """Tridiagonal FV system (lower, main, upper, b) and kernel K [cm^3/s]."""
    Dx, s, Jinj, r_dry, h, eta = (jnp.exp(params[i]) for i in range(6))
    T, p = cond[0], cond[1]

    a = 2.0 * _growth_coefficient(T, p)
    A_k = 2 * SIGMA_W * M_W / (RHO_W * R_GAS * T) * 1e6
    m_s = (4 / 3) * jnp.pi * (r_dry * 1e-6) ** 3 * RHO_S
    B_k = 3 * NU_S * m_s * M_W / (4 * jnp.pi * RHO_W * M_S) * 1e18
    C_stk = 2 * (RHO_W - p / (287.0 * T)) * G / (9 * MU_AIR)

    drift = a * (s - (A_k / _R - B_k / _R**3))
    drift_face = 0.5 * (drift[:-1] + drift[1:])
    lam = C_stk * 1e-12 / h * _XC

    Pe = drift_face * DX / Dx
    alpha = (Dx / DX) * _bernoulli(-Pe)
    beta = -(Dx / DX) * _bernoulli(Pe)
    main = (lam * DX).at[:-1].add(alpha).at[1:].add(-beta)
    lower = jnp.concatenate([jnp.zeros(1), -alpha])
    upper = jnp.concatenate([beta, jnp.zeros(1)])
    b = jnp.zeros(N_CELLS).at[0].set(Jinj)
    K = eta * C_stk * _K_SHAPE
    return lower, main, upper, b, K


def _coal_source(N, K):
    """Cell-integrated coalescence gain - loss, cm^-3 s^-1."""
    n = N * DX
    P = 0.5 * (K * jnp.outer(n, n)).ravel()
    gain = (jnp.zeros(N_CELLS).at[_LO].add(P * _F_LO)
            + jnp.zeros(N_CELLS).at[_HI].add(P * _F_HI))
    return gain - n * (K @ n)


def _residual(N, params, cond):
    lower, main, upper, b, K = _operators(params, cond)
    AN = main * N
    AN = AN.at[1:].add(lower[1:] * N[:-1]).at[:-1].add(upper[:-1] * N[1:])
    return AN - b - _coal_source(N, K)


def _jacobian_N(N, params, cond):
    """Dense dF/dN = A - d(source)/dN (exact, see CoalescenceOperator.jacobian)."""
    lower, main, upper, b, K = _operators(params, cond)
    n = N * DX
    Kn_pair = (K * n[None, :]).ravel()
    G = (jnp.zeros(N_CELLS * N_CELLS).at[_LO_FLAT].add(Kn_pair * _F_LO)
         + jnp.zeros(N_CELLS * N_CELLS).at[_HI_FLAT].add(Kn_pair * _F_HI)
         ).reshape(N_CELLS, N_CELLS)
    dS = (G - jnp.diag(K @ n) - n[:, None] * K) * DX
    A = jnp.diag(main) + jnp.diag(upper[:-1], 1) + jnp.diag(lower[1:], -1)
    return A - dS


@jax.custom_jvp
def _solve_N(params, cond):
    """Steady N with coalescence: Newton from the linear solution, with backtracking."""
    lower, main, upper, b, K = _operators(params, cond)
    N0 = tridiagonal_solve(lower, main, upper, b[:, None])[:, 0]
    scale = b[0]

    def fnorm(N):
        return jnp.linalg.norm(_residual(N, params, cond)) / scale

    def cond_fn(state):
        N, r, it = state
        return (r > NEWTON_TOL) & (it < NEWTON_MAX_ITER)

    def body(state):
        N, r, it = state
        step = jnp.linalg.solve(_jacobian_N(N, params, cond), -_residual(N, params, cond))

        def bt_cond(s):
            t, r_new = s
            return (r_new >= r) & (t > 1e-4)

        def bt_body(s):
            t, _ = s
            return t / 2, fnorm(N + (t / 2) * step)

        t, r_new = jax.lax.while_loop(bt_cond, bt_body, (1.0, fnorm(N + step)))
        return N + t * step, r_new, it + 1

    N, r, it = jax.lax.while_loop(cond_fn, body, (N0, fnorm(N0), 0))
    return N


@_solve_N.defjvp
def _solve_N_jvp(primals, tangents):
    # Implicit function theorem: F(N(theta), theta) = 0
    #   => dN = -(dF/dN)^-1 (dF/dtheta . dtheta)
    params, cond = primals
    dparams, dcond = tangents
    N = _solve_N(params, cond)
    _, dF = jax.jvp(lambda p, c: _residual(N, p, c), (params, cond), (dparams, dcond))
    dN = -jnp.linalg.solve(_jacobian_N(N, params, cond), dF)
    return N, dN


def solve_N(params, record):
    """Steady number density N at the cell centres, cm^-3 um^-2."""
    cond = jnp.array([record["T"], record["p"]], dtype=float)
    return _solve_N(jnp.asarray(params, dtype=float), cond)


def expected_counts(params, record):
    """Expected counts in all K bins: mu = V * dx * sum of N over each bin."""
    N = solve_N(params, record)
    # Direct per-bin sums (not differences of a cumulative sum, which loses
    # all precision in the near-empty large-radius bins).
    return record["V"] * DX * jnp.zeros(K_BINS + 2).at[_CELL_BIN].add(N)[1:-1]
