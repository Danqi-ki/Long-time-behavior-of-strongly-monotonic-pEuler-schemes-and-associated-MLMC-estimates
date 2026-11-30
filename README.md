# Strongly monotone polygonal Euler schemes and MLMC

Code accompanying the pEuler manuscript. The review branch `cleanup-v1-YW-30092026` contains targeted numerical corrections; the original `main` branch has not been modified.

## Repository structure

- `src/`: scalar pEuler/TAEM kernels and shared corrected MLMC helpers.
- `scripts/`: timing experiment entry points and idempotent cleanup scripts.
- `notebooks/`: figure notebooks, with obsolete cell outputs cleared.
- `figures/`: historical images, retained unchanged; newly run notebooks write to `figures/regenerated/`.
- `tests/`: regression tests for cut-offs, Brownian scaling/coupling, grid counts and sample allocation.
- `docs/CLEANUP_v1_YW_30092026.md`: change rationale and limitations.

## Installation and tests

From the repository root, preferably in a fresh Python 3.11 environment:

```bash
python -m pip install numpy scipy sympy mpmath matplotlib pandas seaborn scikit-learn nbformat ipykernel
python -m unittest discover -s tests -v
```

The original `requirements.txt` is retained as the historical environment specification. The commands above install the smaller set needed by the existing code and tests, without claiming exact reproduction of the historical environment.

Open notebooks from the repository root or its `notebooks` directory. Timing scripts can be run as, for example:

```bash
python scripts/Table1-time_cost_pEuler_MLMC.py
```

These timing runs can be expensive. Their calibration constants have not been re-estimated after the fixes. Check the **achieved RMSE**, rather than treating the requested epsilon as a verified error bound.

## Numerical conventions

`BMBase(1, ...)` supplies cumulative unit-normal increments to the strong-error solvers. Coarse sums are divided by the square root of their aggregation factor; each update then applies exactly one physical `sqrt(h)`. The reference solver is backward Euler and `generate_error_list` returns RMSE, not MSE.

`K` is the finest level, so the hierarchy contains `K+1` levels. MLMC horizons are rounded upward on the common `h0` grid to preserve fine/coarse terminal times and coarse marginals exactly. `Nl_generator` uses a finite-sum allocation with positive ceiling-rounded sample counts for all variance-exponent regimes.

## Results requiring regeneration

No historical figure, fitted slope or timing table was rerun as part of this cleanup. Figure 2 must be regenerated after the noise correction; MLMC results must be regenerated after grid/allocation corrections. Figure 3 had correct noise scaling but off-by-one time indexing. Figure 4 also passed `K` where the monotonicity constant `L` was required.

The scripts named `Table3-*` and the Figure 6 notebook simulate **noisy drift with the absolute-value observable**. They must not be silently relabelled as the deterministic-drift `x**2` experiment shown in the supplied manuscript. The provenance of those polynomial-observable results still needs reconciliation.

Some historical step sizes are outside the sufficient theorem restriction, and `alpha=1/2` is outside the proved parameter range. Such runs are empirical, not theorem validation. The current manuscript also has an unresolved Theorem 3.3 proof step; passing code tests does not certify that proof.
