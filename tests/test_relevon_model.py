"""
The Relevon model (relevon/model.py, JAX) must solve the same problem as the
tpm_coalescence solver (NumPy, used in the notebooks). These tests run both at
the same parameters and require the steady distributions to agree, so a change
to the physics in one place that is not made in the other fails here.

Also checks that relevon/statistical_configuration.py agrees with the model
(number of predictions and bin positions).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from fp_smol.grid import make_grid
from fp_smol.physics import (xi1_func, kohler_params, drift_kohler,
                             air_density, stokes_settling_coefficient)
from fp_smol.solver_steady import settling_loss_rate
from tpm_coalescence.kernel import gravitational_kernel
from tpm_coalescence.coalescence import CoalescenceOperator
from tpm_coalescence.solver_steady_coal import solve_steady_coalescence

RELEVON = Path(__file__).resolve().parent.parent / "relevon"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"relevon_{name}", RELEVON / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


model = _load("model")
config = _load("statistical_configuration")
RECORD = config.records[0]

# (D_x [um^4/s], s, J_inj [cm^-3 s^-1], r_dry [um], h [m], eta)
BENCHMARK = (1.0, 9e-4, 100.0, 0.065, 1.0, 1.0)
VARIED = (10.0, 1.2e-3, 30.0, 0.08, 0.8, 3.0)     # every parameter moved


def numpy_solution(Dx, s, Jinj, r_dry, h, eta, record):
    """Same problem with the notebook's solver, in SI; returned in cm^-3 um^-2."""
    T, p = record["T"], record["p"]
    grid = make_grid(model.R_MIN * 1e-6, model.R_MAX * 1e-6, model.N_CELLS)
    C_stk = stokes_settling_coefficient(rho_air=air_density(T, p))
    A_k, B_k = kohler_params(T, r_dry * 1e-6)
    Ax_c = drift_kohler(2 * xi1_func(T, p) / 1e12, s, grid.xc, A_k, B_k)
    lam = settling_loss_rate(grid.xc, C_stk, h)
    op = CoalescenceOperator(grid, gravitational_kernel(grid.r_c, C_stk, eta=eta))
    res = solve_steady_coalescence(grid, Ax_c, Dx * 1e-24, lam, Jinj * 1e6, op)
    return res.N * 1e-18                         # m^-3 m^-2 -> cm^-3 um^-2


@pytest.mark.parametrize("values", [BENCHMARK, VARIED], ids=["benchmark", "varied"])
def test_model_matches_numpy_solver(values):
    theta = np.log(np.array(values))
    N_jax = np.asarray(model.solve_N(theta, RECORD))
    N_np = numpy_solution(*values, RECORD)
    assert np.max(np.abs(N_jax - N_np)) < 1e-10 * np.max(np.abs(N_np))


def test_statistical_configuration_matches_model():
    theta = np.log(np.array(BENCHMARK))
    assert len(model.parameter_names) == model.n_params == 6
    for i, record in enumerate(config.records):
        y = model.predict_record(theta, record)
        assert y.size == config.kwargs["prediction_layout"][i]
        assert len(config.kwargs["sigma"]) == sum(config.kwargs["prediction_layout"])
        x = config.plot_record(record)["x"]
        assert np.allclose(x, model.BIN_CENTERS_R[model.observed_bins(record)])
