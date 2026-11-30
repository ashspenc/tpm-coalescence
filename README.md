# tpm-coalescence

**Can measured droplet size distributions from a cloud chamber tell us how strong
collision–coalescence is, and under what chamber conditions does it become detectable?**

## Background

The steady FP-Smol model describes the droplet size distribution in a turbulent
cloud chamber: droplets are injected at the smallest size, grow by condensation,
spread in size by turbulent fluctuations, and fall out by settling. This project
adds **collision–coalescence** (droplets colliding and merging) to that model and
asks whether its effect can be seen in, and measured from, chamber data.

## The three questions

1. **How big is the effect?**
   Solve the steady model with and without coalescence and compare the size
   distributions. How many droplets does coalescence remove, and how does that
   depend on the chamber conditions?

2. **Can the data measure it?**
   Use Relevon (Fisher information and MBAM model reduction) to find whether the
   strength of coalescence can be pinned down from measured counts, or whether it
   trades off against other parameters.

3. **How would you design an experiment to measure it?**
   Find which chamber conditions (for example, several injection rates) make the
   coalescence strength measurable.

## Relevon files (`relevon/`)

These are the files uploaded to Relevon. Each follows the Relevon template for its role.

| File | Relevon role | What it is |
|---|---|---|
| `full.py` | Model `full` | Steady FP-Smol without coalescence (5 parameters: `log_Dx`, `log_s`, `log_Jinj`, `log_r_dry`, `log_h`) |
| `full_coal.py` | Model `full_coal` | `full` plus coalescence with the Hall kernel, scaled by a 6th parameter `log_eta` |
| `parameters.py`, `parameters_coal.py` | Parameters | Starting values for each model (also the true values of the synthetic data) |
| `nominal.py` | Statistical configuration | Chamber conditions (records), the 19 instrument bins (1 µm wide, 1–20 µm), σ = 1 |
| `dataset.py`, `dataset_coal.py` | Dataset | Synthetic counts from each model, stored as `2√counts` |
| `datasets/counts_*.json` | Dataset import | The same data in the format Relevon imports (fit against these) |
| `datasets/counts_*_table.csv` | (none) | The same data as a readable table, not for import |

Both models predict `2√(expected counts)` in each bin, which makes Poisson counts
roughly Gaussian with σ = 1, as Relevon's likelihood assumes. With η → 0,
`full_coal` reduces exactly to `full`.

## Question 1: the coalescence solver

| Path | What it is |
|---|---|
| `src/tpm_coalescence/kernel.py` | Collision kernel: K = π(r_i + r_j)² · \|v_fall(r_i) − v_fall(r_j)\| · E, with Hall (1980) efficiencies |
| `src/tpm_coalescence/coalescence.py` | Smoluchowski operator (coalescence gain − loss per size cell, conserving number and volume of each merger) and a box model |
| `src/tpm_coalescence/solver_steady_coal.py` | Steady FP-Smol + coalescence, F(N) = A N − b − S(N) = 0, solved by Newton's method starting from the solution without coalescence |
| `src/tpm_coalescence/grid_log.py` | Log-spaced grid for the box model |
| `tests/` | Tests: kernel and operator (incl. exact Golovin solution), solver (zero kernel, number budget, Jacobian, convergence) |
| `scripts/coalescence_box_model.py` | Coalescence-only validation; writes `figures/golovin_validation.png` and `figures/hall_box_model.png` |
| `notebooks/q1_coalescence_effect.ipynb` | Solves the benchmark chamber with and without coalescence and compares them |

The base Fokker–Planck solver (`fp_smol`: grid, physics, steady solve) is installed
read-only from [dawsoncollins99/fp-smol](https://github.com/dawsoncollins99/fp-smol),
pinned to a commit in `pyproject.toml`.

### Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[relevon,dev]"
.venv/bin/python -m pytest tests
```

For the notebook, pick `.venv/bin/python` as the kernel.
