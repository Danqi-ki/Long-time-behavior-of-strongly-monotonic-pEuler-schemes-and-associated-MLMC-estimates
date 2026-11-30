# Polygonal Euler Schemes and Multilevel Monte Carlo

Python research code for scalar polygonal Euler (pEuler) schemes and Monte Carlo (MC) / multilevel Monte Carlo (MLMC) estimation. The repository also contains a tamed adaptive Euler method (TAEM) implementation used as a comparison method.

This is a **code and selected timing-benchmark release**, not a complete reproduction package for every figure or claim in the accompanying manuscript. Historical simulation logs, notebooks, and generated outputs are not included.

## Repository layout

```text
.
├── src/
│   ├── peuler_numerics.py              # pEuler numerical kernels, coupling, grids, allocation
│   ├── funcs_mlmc.py                   # pEuler MC/MLMC and auxiliary routines
│   ├── funcs_strong_convergence.py     # Strong-convergence analysis utilities
│   └── TAEMethod.py                    # TAEM MC/MLMC implementation and diagnostics
├── scripts/
│   ├── Table1_pEuler_MC_final_20seeds.py
│   ├── Table1_pEuler_MLMC_final_20seeds.py
│   ├── Table1_TAEM_MC_final_20seeds.py
│   ├── Table1_TAEM_MLMC_final_20seeds.py
│   ├── Table3_pEuler_MC_final_20seeds.py
│   ├── Table3_pEuler_MLMC_final_20seeds.py
│   ├── Table3_TAEM_MC_final_20seeds.py
│   └── Table3_TAEM_MLMC_final_20seeds.py
├── test/
│   └── test.py                         # Numerical regression tests
├── requirements.txt                   # Historical environment package list
├── LICENSE
└── README.md
```

## Installation

Use a recent Python 3 environment in a fresh virtual environment. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy sympy mpmath matplotlib scikit-learn
```

The command above installs the direct third-party dependencies imported by the included Python sources and experiment scripts. The supplied `requirements.txt` is a larger historical environment snapshot and has **not** been reduced to a tested, minimal lockfile. Exact environment-level reproducibility requires recording the versions used for each numerical run.

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Run tests

From the repository root:

```bash
python -m unittest discover -s test -v
```

These tests check numerical identities and implementation invariants, including drift truncation, Brownian scaling and coupling, grid alignment, level selection, and sample allocation. Passing them does **not** establish a manuscript theorem or certify the achieved statistical accuracy of a full simulation.

## Run the timing experiments

Run an experiment from the repository root, for example:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -u scripts/Table1_pEuler_MLMC_final_20seeds.py
```

The eight available benchmark entry points are:

| Benchmark | MC | MLMC |
|---|---|---|
| Table 1, pEuler | `Table1_pEuler_MC_final_20seeds.py` | `Table1_pEuler_MLMC_final_20seeds.py` |
| Table 1, TAEM | `Table1_TAEM_MC_final_20seeds.py` | `Table1_TAEM_MLMC_final_20seeds.py` |
| Table 3, pEuler | `Table3_pEuler_MC_final_20seeds.py` | `Table3_pEuler_MLMC_final_20seeds.py` |
| Table 3, TAEM | `Table3_TAEM_MC_final_20seeds.py` | `Table3_TAEM_MLMC_final_20seeds.py` |

These scripts use 20 explicit seeds per target tolerance and the target-tolerance list `0.5, 0.01, 0.005, 0.0025`. They print per-run estimates, absolute errors, run times, and summary statistics to standard output. To preserve a log, redirect output to a directory you create locally:

```bash
mkdir -p outputs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -u scripts/Table1_pEuler_MLMC_final_20seeds.py \
  2>&1 | tee outputs/table1_peuler_mlmc.log
```

**Computational cost warning:** Some tight-tolerance MC runs can be very expensive. The supplied scripts are full benchmark entry points, not a quick-start demo, and they do not provide automatic per-run checkpoint/resume. Avoid running the full suite merely to verify installation; use the unit tests first.

## Benchmark settings and interpretation

- The pEuler MLMC scripts use `c2 = 0.9`; pEuler MC scripts use `c5 = 0.22`.
- The TAEM MC scripts use `c5 = 0.22`; TAEM MLMC uses its own parameter/allocation procedure, rather than the pEuler `c2` setting.
- The numeric constants are **experimental configurations**, not proven universal error bounds or verified optimal choices.
- Target `epsilon` is an accuracy tolerance; achieved RMSE must be measured separately against the reference value. Do not assume that a requested tolerance was attained.
- The scripts are intended to be run from the repository root so that `src` imports resolve correctly.

The label `final_20seeds` identifies this selected benchmark configuration; it does not imply independent validation of every result.

## Numerical conventions and limitations

The implemented pEuler state is scalar; vector-valued NumPy arrays represent batches of independent scalar sample paths, not a multidimensional state. The coupling routines share Brownian increments across fine and coarse grids. The MLMC hierarchy counts levels `0, ..., K`, with `K` the finest level. Simulation horizons are aligned with nested grids rather than silently truncating intervals.

Some empirical step-size or parameter choices may fall outside the sufficient assumptions of the corresponding theoretical results; in particular, `alpha = 1/2` is outside the stated theorem range. Numerical experiments must not be presented as a proof of those results.

**Important Table 3 provenance limitation:** The `Table3_*` timing scripts implement a noisy-drift experiment with the absolute-value observable. They should not be presented without qualification as reproducing a deterministic-drift, polynomial (`x**2`) experiment from a different manuscript specification. Reconcile the precise model and observable before claiming figure/table equivalence.

The numerical regression tests do not establish all claims in the manuscript, and additional mathematical and experimental validation may be needed. The original cleanup notes also identified an unresolved proof issue in Theorem 3.3; this code release does not resolve or certify it.

## Reproducibility and results

No generated timing logs, per-run outputs, or historical notebooks are distributed in this minimal release. For a reproducible report, record the Git commit, Python and dependency versions, experiment script, parameter choices, seed list, and per-run results. Retain original run records separately for auditing.

## Licence

See [`LICENSE`](LICENSE) for the repository's licence. Confirm that the listed licence and rights holder(s) have been approved for public release before changing a private research repository to public.
