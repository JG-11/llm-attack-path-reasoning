"""Sample size for the paired C1 against C2 comparison (Reviewer 1, C1).

The test is McNemar's (exact, on the discordant pairs). Power depends on the
difference in discovery rate d = p10 - p01 and on the proportion of discordant
pairs psi = p10 + p01. Two methods are reported and should agree:
  - the normal approximation of Connor (1987, Biometrics 43:207-211);
  - Monte Carlo power of the exact conditional test actually used in the paper.

psi is taken from the first paired sample (10 discordant pairs out of 32), and
also at 0.20 and 0.40 to show the sensitivity to that guess.

Run:  python analysis/power_c1c2.py
"""
import math

import numpy as np
from scipy.stats import binomtest, norm


def n_connor(d, psi, alpha=0.05, power=0.80):
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return math.ceil((za * math.sqrt(psi) + zb * math.sqrt(psi - d * d)) ** 2 / (d * d))


def power_exact(n, d, psi, alpha=0.05, sims=4000, seed=1):
    rng = np.random.default_rng(seed)
    p10, p01 = (psi + d) / 2, (psi - d) / 2
    hits = 0
    for _ in range(sims):
        c = rng.multinomial(n, [p10, p01, 1 - psi])
        m = c[0] + c[1]
        if m and binomtest(int(c[0]), int(m), 0.5).pvalue < alpha:
            hits += 1
    return hits / sims


def mdd(n, psi, alpha=0.05, power=0.80):
    """Smallest difference detectable with the given power (Connor)."""
    lo, hi = 0.001, psi
    for _ in range(60):
        mid = (lo + hi) / 2
        if n_connor(mid, psi, alpha, power) > n:
            lo = mid
        else:
            hi = mid
    return hi


if __name__ == "__main__":
    print("Pairs needed for 80% power, alpha 0.05 (Connor), and exact-test power at that n")
    for psi in (0.20, 10 / 32, 0.40):
        for d in (0.05, 0.10, 0.15, 0.20):
            if d >= psi:
                continue
            n = n_connor(d, psi)
            print(f"  psi={psi:.3f} d={d:.2f}: n={n:5d}   exact-test power at n: "
                  f"{power_exact(n, d, psi):.2f}")
    print("\nMinimum detectable difference (80% power) for designs that the main grid allows")
    for n in (32, 80, 160, 320):
        print(f"  n={n:3d}: " + ", ".join(f"psi={p:.2f} -> {100 * mdd(n, p):.1f} pts"
                                          for p in (0.20, 10 / 32, 0.40)))
    print("\nExact-test power of the original 32 pairs for d=0.10, psi=0.3125:",
          power_exact(32, 0.10, 10 / 32))
