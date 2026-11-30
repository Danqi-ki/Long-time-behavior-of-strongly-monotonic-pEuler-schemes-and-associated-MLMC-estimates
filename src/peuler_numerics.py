"""
Numerical kernels and multilevel discretisation utilities for
polygonal Euler (pEuler) schemes.

This module provides:
    - Truncation radii and modified drift coefficients.
    - Scalar pEuler path simulation with additive noise.
    - Coupled fine/coarse trajectories for MLMC.
    - Nested time grids and aligned simulation horizons.
    - MLMC level selection and sample allocation.

Numerical conventions
---------------------
The stochastic state is one-dimensional. Array inputs represent
independent sample paths rather than state coordinates.

Pathwise Brownian inputs are cumulative sums of standard normal
increments. Physical Brownian scaling is applied by the solver.

See the project documentation for the mathematical assumptions,
parameter restrictions, and reproducibility details.
"""


import numpy as np
from scipy import optimize


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def compute_sn(n, alpha, L, b0, drift_original, lb=1):
    """Both half-lines of a continuous scalar monotone remainder are checked.

    A failed bracket raises, rather than asserting an infinite cut-off without
    proof. For a known empty threshold set, pass sn=np.inf to compute_bn.
    """
    n = _positive(n, "n")
    alpha = _positive(alpha, "alpha")
    L = _positive(L, "L")
    if not np.isclose(float(drift_original(0.0)), b0, rtol=1e-12, atol=1e-12):
        raise ValueError("b0 must equal drift_original(0)")
    threshold = n ** alpha
    def residual(radius):
        fp = b0 - float(drift_original(radius)) - L * radius
        fm = b0 - float(drift_original(-radius)) + L * radius
        return max(abs(fp), abs(fm)) - threshold
    upper = max(1.0, float(lb))
    for _ in range(60):
        value = residual(upper)
        if np.isfinite(value) and value >= 0:
            return float(optimize.brentq(residual, 0.0, upper))
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite drift while bracketing the cut-off")
        upper *= 2.0
    raise RuntimeError("Cut-off not bracketed; check the drift or establish s_h=infinity analytically")


def compute_bn(x, h, sn, alpha, L, b0, drift_original):
    """The manuscript's polygonal drift, elementwise for scalar path batches."""
    h = _positive(h, "h")
    x = np.asarray(x, dtype=float)
    if np.isposinf(sn):
        return np.asarray(drift_original(x), dtype=float)
    if not np.isfinite(sn) or sn <= 2:
        raise ValueError("The polygonal construction requires sn > 2")
    radius = np.abs(x)
    t = np.clip(sn - radius, 0.0, 1.0)
    r = np.clip(radius - sn + 2.0, 0.0, 1.0)
    # Do not evaluate an overflowing nonlinear drift where it is cut off.
    remainder = np.zeros_like(x)
    active = t > 0
    z = x[active]
    remainder[active] = t[active] * (b0 - drift_original(z) - L * z)
    return b0 - L * x - remainder - h ** (-alpha) * r * x


def peuler_path_sols_generator(W, h_list, h_ref, alpha, L, b0,
                               drift_original, arg_diff, initial):
    """Coupled terminal values from W=BMBase(1, n_ref, N)."""
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[1] < 2 or not np.isfinite(W).all():
        raise ValueError("W must have shape (paths, increments + 1) and finite entries")
    h_ref = _positive(h_ref, "h_ref")
    n_ref = W.shape[1] - 1
    values = []
    for h in h_list:
        h = _positive(h, "h")
        factor = int(round(h / h_ref))
        if factor < 1 or not np.isclose(h / h_ref, factor, rtol=1e-12, atol=1e-12):
            raise ValueError("Each h must be an integer multiple of h_ref")
        if n_ref % factor:
            raise ValueError("The terminal time must lie on every coarse grid")
        xi = np.diff(W[:, ::factor], axis=1) / np.sqrt(factor)
        state = np.broadcast_to(np.asarray(initial, dtype=float), (W.shape[0],)).copy()
        sn = compute_sn(1.0 / h, alpha, L, b0, drift_original)
        for j in range(xi.shape[1]):
            state += h * compute_bn(state, h, sn, alpha, L, b0, drift_original)
            state += arg_diff * np.sqrt(h) * xi[:, j]
        if not np.isfinite(state).all():
            raise FloatingPointError("Non-finite pEuler terminal state")
        values.append(state)
    return values


def _integer_steps(T, h):
    """Exact grid count; do not silently shorten an interval."""
    h = _positive(h, "h")
    T = float(T)
    if not np.isfinite(T) or T < 0:
        raise ValueError("T must be finite and nonnegative")
    ratio = T / h
    count = int(round(ratio))
    if not np.isclose(ratio, count, rtol=1e-11, atol=1e-10):
        raise ValueError("T is not on the grid; use aligned_time_horizons before MLMC")
    return count


def aligned_time_horizons(h_seq, T_seq):
    """Round upwards on the common h0 grid, preserving all MLMC marginals.

    The perturbation of each requested horizon is smaller than h0.
    """
    hs = np.asarray(h_seq, dtype=float)
    ts = np.asarray(T_seq, dtype=float)
    if hs.ndim != 1 or hs.size == 0 or hs.shape != ts.shape:
        raise ValueError("h_seq and T_seq must be nonempty arrays of equal length")
    if not np.isfinite(hs).all() or np.any(hs <= 0) or not np.isfinite(ts).all() or np.any(ts < 0):
        raise ValueError("Steps must be positive and horizons nonnegative")
    if np.any(np.diff(ts) < -1e-12):
        raise ValueError("T_seq must be nondecreasing")
    if not np.allclose(hs, hs[0] * 2.0 ** (-np.arange(len(hs))), rtol=1e-12, atol=0):
        raise ValueError("This coupling requires dyadic nested grids")
    ratio = ts / hs[0]
    nearest = np.rint(ratio)
    count = np.where(np.isclose(ratio, nearest, rtol=1e-12, atol=1e-12), nearest, np.ceil(ratio))
    return hs[0] * count


def EulerPoly_full_additive(x0, h, T, N_copy, sn, alpha, L, b0, drift_original, arg_diff):
    n = _integer_steps(T, h)
    N_copy = int(N_copy)
    if N_copy < 1:
        raise ValueError("N_copy must be positive")
    state = np.broadcast_to(np.asarray(x0, dtype=float), (N_copy,)).copy()
    for _ in range(n):
        state += h * compute_bn(state, h, sn, alpha, L, b0, drift_original)
        state += arg_diff * np.sqrt(h) * np.random.standard_normal(N_copy)
    return state


def EulerPoly_coupling_full_additive(x0, y0, h_c, T, N_copy, sn_f, sn_c,
                                     alpha, L, b0, drift_original, arg_diff):
    n = _integer_steps(T, h_c)
    fine = np.broadcast_to(np.asarray(x0, dtype=float), (int(N_copy),)).copy()
    coarse = np.broadcast_to(np.asarray(y0, dtype=float), (int(N_copy),)).copy()
    h_f = h_c / 2
    for _ in range(n):
        z = np.random.standard_normal((int(N_copy), 2))
        coarse += h_c * compute_bn(coarse, h_c, sn_c, alpha, L, b0, drift_original)
        coarse += arg_diff * np.sqrt(h_c) * (z[:, 0] + z[:, 1]) / np.sqrt(2)
        for j in range(2):
            fine += h_f * compute_bn(fine, h_f, sn_f, alpha, L, b0, drift_original)
            fine += arg_diff * np.sqrt(h_f) * z[:, j]
    return coarse, fine


def h_sequence(hbase, h0, K):
    """K is the finest level: return levels 0,...,K, inclusive."""
    hbase, h0 = _positive(hbase, "hbase"), _positive(h0, "h0")
    if not 0 < hbase < 1 or int(K) != K or K < 0:
        raise ValueError("Require 0<hbase<1 and an integer finest level K>=0")
    return (h0 * hbase ** np.arange(int(K) + 1)).tolist()


def Tl_generator(h_seq, L, alpha, tao):
    """Use actual h0, not an unrelated stability bound; alpha is retained."""
    L, tao = _positive(L, "L"), _positive(tao, "tao")
    hs = np.asarray(h_seq, dtype=float)
    if np.any((hs <= 0) | (hs >= 1)):
        raise ValueError("The logarithmic schedule requires 0<h_k<1")
    return aligned_time_horizons(hs, -tao * np.log(hs) / (2 * L)).tolist()


def Nl_generator(epsilon, c2, h_seq, beta):
    """Finite-sum allocation for every beta regime, rounded up (never down).

    Var(Z_k)<=c2*h_k**beta/N_k implies total variance<=epsilon**2/2.
    This is conservative, not claimed optimal when cost also contains T_k.
    """
    eps, c2, beta = _positive(epsilon, "epsilon"), _positive(c2, "c2"), _positive(beta, "beta")
    hs = np.asarray(h_seq, dtype=float)
    if hs.ndim != 1 or not hs.size or np.any(hs <= 0) or not np.isfinite(hs).all():
        raise ValueError("h_seq must contain finite positive steps")
    total = np.sum(hs ** ((beta - 1) / 2))
    numbers = np.ceil(2 * eps ** -2 * c2 * total * hs ** ((beta + 1) / 2))
    if not np.isfinite(numbers).all() or np.any(numbers > np.iinfo(np.int64).max):
        raise OverflowError("Sample counts exceed the supported integer range")
    return np.maximum(numbers.astype(np.int64), 1).tolist()


def L_value(epsilon, hbase, h0, c1, gamma):
    eps, h0, c1, rho = (_positive(v, k) for v, k in
                       [(epsilon, "epsilon"), (h0, "h0"), (c1, "c1"), (gamma, "gamma")])
    if not 0 < hbase < 1:
        raise ValueError("hbase must lie in (0,1)")
    return max(0, int(np.ceil(np.log(np.sqrt(2) * c1 * h0 ** rho / eps) / (rho * np.log(1 / hbase)))))


def h_star(L, alpha):
    """Stability part only; the manuscript also requires h < bar h."""
    L = _positive(L, "L")
    if not 0 < alpha < 0.5:
        raise ValueError("The stability theorem requires 0<alpha<1/2")
    return (L / (4 * (L + 1) ** 2)) ** (1 / (1 - 2 * alpha))
