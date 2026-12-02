# tpm-coalescence

**Can measured droplet size distributions from a cloud chamber tell us how strong collision–coalescence is, and under what chamber conditions does it become detectable?**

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
   Use Fisher Information to find whether the
   strength of coalescence can be pinned down from measured counts, or whether it
   trades off against other parameters.

3. **How would you design an experiment to measure it?**
   Find which chamber conditions make the
   coalescence strength measurable.



## Question 1: the coalescence solver

| Path | What it is |
|---|---|
| `src/tpm_coalescence/kernel.py` | Collision kernel: K = π(r_i + r_j)² · \|v_fall(r_i) − v_fall(r_j)\| · E, with Hall (1980) efficiencies |
| `src/tpm_coalescence/coalescence.py` | Smoluchowski operator: coalescence gain − loss per size cell, conserving number and volume of each merger |
| `src/tpm_coalescence/solver_steady_coal.py` | Steady FP-Smol + coalescence, F(N) = A N − b − S(N) = 0, solved by Newton's method starting from the solution without coalescence |
| `tests/` | Kernel and operator tests, including a coalescence-only box model checked against the exact Golovin solution; solver tests (zero kernel, number budget, Jacobian, convergence) |
| `notebooks/coal_effect.ipynb` | Question 1: solves the chamber with and without coalescence, and how the effect depends on concentration and kernel strength |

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


## Relevon files (`relevon/`) Not Included in project

I attempted to create relevon file for my model. However after realizing i was leaning too heavily on Claude and not understanding the content I decided to head in different direction. Relevon was not included in my poster. I would guess that Relevon is better suited to a simpler model.

These are the files uploaded to Relevon. Each follows the Relevon template for its role.

| File | Relevon role | What it is |
|---|---|---|
| `model.py` | Model | Steady FP-Smol with coalescence (Hall kernel scaled by η), 6 parameters: `log_Dx`, `log_s`, `log_Jinj`, `log_r_dry`, `log_h`, `log_eta`. A JAX re-implementation of `src/tpm_coalescence`, so Relevon gets exact derivatives |
| `parameters.py` | Parameters | Starting values (also the true values of the synthetic data) |
| `statistical_configuration.py` | Statistical configuration | Chamber conditions (records), the 19 instrument bins (1 µm wide, 1–20 µm), σ = 1 |
| `dataset_coal.py` | Dataset | Synthetic counts from the model, stored as `2√counts` |
| `datasets/counts_coal.json` | Dataset import | The same data in the format Relevon imports (fit against this) |
| `datasets/counts_coal_table.csv` | (none) | The same data as a readable table, not for import |

The model predicts `2√(expected counts)` in each bin, which makes Poisson counts
roughly Gaussian with σ = 1, as Relevon's likelihood assumes. With η → 0
(`log_eta` → −∞) coalescence switches off.

The dataset is synthetic. `scripts/make_synthetic_data.py` runs `model.py` at the
values in `parameters.py` for each record, draws Poisson counts (seed 0), and writes
`dataset_coal.py`, `datasets/counts_coal.json` and the table. Rerun it after
changing the records, parameters or model:

```bash
.venv/bin/python scripts/make_synthetic_data.py        # optional argument: seed
```

# AI Disclosure

Coding in this repo was assisted by Claude.
