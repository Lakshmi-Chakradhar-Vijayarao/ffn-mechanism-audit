"""Exact minimum detectable AUROC (one-sided 0.05) and binormal power of the
held-out gate at 8:575 and 30:575, for the Qwen2.5-1.5B-Instruct A2 retest.
Vectorized form of code/51's exact Mann-Whitney null; first reproduces two
stored code/51 rows (10:475, 8:21). Output: results/a2_qwen_gate_mde_power.txt."""
import json, numpy as np, sys
from math import sqrt
from scipy.stats import norm
def null_pmf(m, n):
    # vectorized version of code/51 exact_u_null recursion f(m,n,u)=f(m-1,n,u-n)+f(m,n-1,u), log-safe floats
    prev = [np.ones(1)] * (n + 1)          # m = 0
    for i in range(1, m + 1):
        cur = [np.ones(1)]
        for j in range(1, n + 1):
            arr = np.zeros(i * j + 1); a = prev[j]; arr[j:j + len(a)] += a; b = cur[j - 1]; arr[:len(b)] += b
            cur.append(arr)
        prev = cur
    c = prev[n]; return c / c.sum()
def crit(m, n):
    p = null_pmf(m, n); tail = np.cumsum(p[::-1])[::-1]; k = np.where(tail <= .05)[0][0]; return k / (m * n), tail[k]
rng = np.random.default_rng(7)
def power(m, n, A, c, nmc=200000):
    mu = sqrt(2) * norm.ppf(A); hits = 0
    for s in range(0, nmc, 2000):
        k = min(2000, nmc - s); pos = rng.normal(mu, 1, (k, m)); neg = rng.normal(0, 1, (k, n))
        u = (pos[:, :, None] > neg[:, None, :]).mean((1, 2)); hits += (u >= c - 1e-12).sum()
    return hits / nmc
for m, n, ref in [(10, 475, 0.6524210526315789), (8, 21, 0.7083333333333334)]:
    c, a = crit(m, n); print(f'check {m}:{n} crit {c:.6f} stored {ref:.6f} match {abs(c-ref)<1e-9}')
for m, n in [(8, 575), (30, 575)]:
    c, a = crit(m, n); print(f'{m}:{n} MDE {c:.4f} alpha {a:.4f} power@0.60 {power(m,n,.60,c):.3f} power@0.65 {power(m,n,.65,c):.3f}', flush=True)
