"""Tuning of mu, lambda, sigma0, rho, beta for the chosen design (plus | correlated | intermediate).
NOT part of the submission (see README note).  Usage:  python tune.py        (full)
                                                         python tune.py quick  (tiny smoke test)
Stage 1: random search on instances 1-3, all 24 functions, dims 5 and 20, score = average rank.
Stage 2: top configs + the default are re-run on HELD-OUT instances 11-15; the winner is chosen there.
"""
import sys, os, csv, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ioh import get_problem, ProblemClass
from ES import ES

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
DESIGN = dict(selection="plus", sigma_mode="correlated", recomb="intermediate")
DEFAULT = dict(mu=15, lam=100, sigma0=1.0, rho=2, beta_deg=5.0)
N_CONFIGS = 3 if QUICK else 40
FUNCS = [1, 10, 15] if QUICK else list(range(1, 25))
DIMS = [5, 20]
STAGE1_INST = [1] if QUICK else [1, 2, 3]
STAGE2_INST = [11] if QUICK else [11, 12, 13, 14, 15]
TOP = 2 if QUICK else 5
SPACE = dict(mu=[5, 10, 15, 20, 30, 50], lam=[30, 50, 100, 200, 400],
             sigma0=[0.5, 1.0, 2.0, 3.0], rho=[2, 3, 5], beta_deg=[2.0, 5.0, 10.0])


def sample(rng):
    while True:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        c = {k: (float(x) if k in ("sigma0", "beta_deg") else int(x)) for k, x in c.items()}
        if c["mu"] < c["lam"] and c["rho"] <= c["mu"]:
            return c


def job(a):
    cid, cfg, fid, dim, inst = a
    p = get_problem(fid, dimension=dim, instance=inst, problem_class=ProblemClass.BBOB)
    ES(p, seed=1000 * inst + 7, **DESIGN, **cfg)
    return cid, fid, dim, inst, max(p.state.current_best.y - p.optimum.y, 1e-8)


def evaluate(configs, instances, ex):
    tasks = [(i, c, f, d, n) for i, c in enumerate(configs) for f in FUNCS for d in DIMS for n in instances]
    res = list(ex.map(job, tasks, chunksize=4))
    cols = [(f, d) for f in FUNCS for d in DIMS]
    M = np.zeros((len(configs), len(cols)))               # mean log10 gap per config x (function, dim)
    for j, (f, d) in enumerate(cols):
        for i in range(len(configs)):
            M[i, j] = np.mean([np.log10(g) for (ci, ff, dd, _, g) in res if ci == i and ff == f and dd == d])
    ranks = M.argsort(axis=0).argsort(axis=0) + 1
    return M, ranks.mean(axis=1), res


def show(configs, M, avg_rank, labels=None, n=10):
    print(f"{'#':>3s} {'avg rank':>9s} {'mean log10':>11s}  config")
    for i in np.argsort(avg_rank)[:n]:
        tag = labels[i] if labels else i
        print(f"{tag:>3} {avg_rank[i]:9.2f} {M[i].mean():11.2f}  {configs[i]}")


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    configs = [DEFAULT] + [sample(rng) for _ in range(N_CONFIGS)]
    print(f"stage 1: {len(configs)} configs x {len(FUNCS)} functions x {len(DIMS)} dims x {len(STAGE1_INST)} instances, "
          f"{os.cpu_count()} cores")
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        M1, r1, res1 = evaluate(configs, STAGE1_INST, ex)
        print(f"stage 1 finished in {time.time() - t0:.0f}s   (config #0 is the default)\n")
        show(configs, M1, r1)
        top = [int(i) for i in np.argsort(r1)[:TOP]]
        finalists = [configs[i] for i in top]
        labels = [str(i) for i in top]
        if 0 not in top:                                   # always include the default for comparison
            finalists.append(DEFAULT); labels.append("0")
        print(f"\nstage 2 (held-out instances {STAGE2_INST}): configs {labels}")
        M2, r2, res2 = evaluate(finalists, STAGE2_INST, ex)
        print(f"finished in {time.time() - t0:.0f}s\n")
        show(finalists, M2, r2, labels)
    best = finalists[int(np.argmin(r2))]
    print("\nWINNER (best average rank on held-out instances):", best)
    os.makedirs("results", exist_ok=True)
    with open("results/tuning_stage1.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["config_id", "fid", "dim", "instance", "gap", "config"])
        for (ci, f, d, n_, g) in res1: w.writerow([ci, f, d, n_, g, configs[ci]])