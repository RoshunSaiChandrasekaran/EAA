"""Design comparison for the ES (NOT part of the submission, see README note).

Runs every variant on the same functions / instances / seeds and reports
  - mean log10 gap to the optimum per function (lower is better)
  - average rank of every variant over the functions (lower is better)
Usage:  python compare.py                 (defaults below)
        python compare.py 20              (dimension 20)
"""
import sys, os, itertools, csv, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ioh import get_problem, ProblemClass
from ES import ES

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 5
FUNCS = range(1, 25)          # all 24 BBOB functions
INSTANCES = list(range(1, 11))   # 10 instances
RUNS = 3                      # runs per instance -> 30 runs per (variant, function)
BASE = dict(mu=15, lam=100, sigma0=1.0, rho=2)

# all combinations: selection x sigma_mode x recombination (18 variants)
VARIANTS = {}
for sel, sm, rc in itertools.product(["comma", "plus"], ["one", "individual", "correlated"],
                                     ["none", "intermediate", "global"]):
    VARIANTS[f"{sel}|{sm}|{rc}"] = dict(BASE, selection=sel, sigma_mode=sm, recomb=rc)

# variants that are actually run (edit freely; use list(VARIANTS) to run all 18)
KEEP = ["comma|individual|intermediate", "plus|individual|intermediate",
        "comma|individual|global", "plus|one|global",
        "comma|correlated|intermediate", "plus|correlated|intermediate",
        "comma|correlated|global", "plus|correlated|global"]
VARIANTS = {k: v for k, v in VARIANTS.items() if k in KEEP}


def job(args):
    name, fid, inst, run = args
    p = get_problem(fid, dimension=DIM, instance=inst, problem_class=ProblemClass.BBOB)
    ES(p, seed=1000 * inst + run, **VARIANTS[name])      # same seeds for every variant
    return name, fid, inst, run, max(p.state.current_best.y - p.optimum.y, 1e-8)


if __name__ == "__main__":
    tasks = [(v, f, i, r) for v in VARIANTS for f in FUNCS for i in INSTANCES for r in range(RUNS)]
    print(f"{len(tasks)} runs, dimension {DIM}, {os.cpu_count()} cores")
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(job, tasks, chunksize=8))

    print(f"finished in {time.time() - t0:.0f}s")
    os.makedirs("results", exist_ok=True)
    with open(f"results/compare_dim{DIM}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["variant", "fid", "instance", "run", "gap"]); w.writerows(res)

    names, funcs = list(VARIANTS), list(FUNCS)
    M = np.zeros((len(names), len(funcs)))                # mean log10 gap
    for a, v in enumerate(names):
        for b, f in enumerate(funcs):
            M[a, b] = np.mean([np.log10(g) for (n, ff, _, _, g) in res if n == v and ff == f])
    ranks = M.argsort(axis=0).argsort(axis=0) + 1         # rank per function (1 = best)

    print(f"\n{'variant':28s} {'avg rank':>9s} {'mean log10 gap':>15s}   per group of functions (mean log10 gap)")
    G = {"F1-5": range(1, 6), "F6-9": range(6, 10), "F10-14": range(10, 15),
         "F15-19": range(15, 20), "F20-24": range(20, 25)}
    groups = {g: [j for j, f in enumerate(funcs) if f in r] for g, r in G.items()}
    print(" " * 54 + "  ".join(f"{g:>7s}" for g in groups))
    for a in np.argsort(ranks.mean(axis=1)):
        print(f"{names[a]:28s} {ranks[a].mean():9.2f} {M[a].mean():15.2f}   " +
              "  ".join(f"{M[a, r].mean():7.2f}" if r else f"{'-':>7s}" for r in groups.values()))