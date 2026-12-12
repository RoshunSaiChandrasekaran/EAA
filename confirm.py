"""Final confirmation of the configuration (NOT part of the submission).
Compares the default with the two tuning finalists on FRESH instances 16-25, dims 2, 5 and 20.
Usage: python confirm.py
"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import wilcoxon
import tune_es as tune

CONFIGS = {
    "default": dict(mu=15, lam=100, sigma0=1.0, rho=2, beta_deg=5.0),
    "#18":     dict(mu=15, lam=200, sigma0=0.5, rho=3, beta_deg=5.0),
    "#11":     dict(mu=30, lam=100, sigma0=2.0, rho=2, beta_deg=5.0),
}
INSTANCES = list(range(16, 26))
tune.DIMS = [2, 5, 20]

if __name__ == "__main__":
    names, cfgs = list(CONFIGS), list(CONFIGS.values())
    cols = [(f, d) for f in tune.FUNCS for d in tune.DIMS]
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        M, rank, _ = tune.evaluate(cfgs, INSTANCES, ex)          # M: configs x (function, dim) mean log10 gap
    print(f"finished in {time.time() - t0:.0f}s\n")
    print(f"{'config':10s} {'avg rank':>9s} {'mean log10':>11s} " + " ".join(f"dim{d:>2d}" for d in tune.DIMS))
    for i, n in enumerate(names):
        per_dim = [M[i, [j for j, (f, d) in enumerate(cols) if d == dd]].mean() for dd in tune.DIMS]
        print(f"{n:10s} {rank[i]:9.2f} {M[i].mean():11.2f} " + " ".join(f"{x:6.2f}" for x in per_dim))
    print()
    for a in names[1:]:
        d = M[names.index(a)] - M[0]                              # negative = a better than default
        print(f"{a} vs default: mean diff {d.mean():+.3f} (log10 gap), better on {(d < 0).sum()}/{len(d)} "
              f"function-dim pairs, Wilcoxon p={wilcoxon(d).pvalue:.3f}")