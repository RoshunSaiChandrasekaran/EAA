"""Generational Evolution Strategy for the BBOB suite (minimisation, x in [-5, 5]^n).

Design options (these are the "what to play" choices of the assignment):
  sigma_mode : "one"        -> a single step size per individual
               "individual" -> one step size per coordinate (self-adaptive)
               "correlated" -> n step sizes + n(n-1)/2 rotation angles per individual
                               (correlated mutation, Schwefel); lets the search distribution rotate
  recomb     : "none" | "intermediate" | "global"   (applied to x and to sigma)
  selection  : "comma" -> (mu, lambda)      "plus" -> (mu + lambda)
"""
import os, sys, shutil
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ioh import get_problem, logger, ProblemClass

LB, UB = -5.0, 5.0

# Default configuration (to be replaced by the winner of the comparison experiments)
CONFIG = dict(mu=15, lam=100, sigma_mode="correlated", recomb="intermediate",
              selection="plus", sigma0=1.0, rho=2, beta_deg=5.0)


def ES(problem, mu=15, lam=100, sigma_mode="individual", recomb="intermediate",
       selection="comma", sigma0=1.0, rho=2, beta_deg=5.0, budget=None, seed=None):
    rng = np.random.default_rng(seed)
    n = problem.meta_data.n_variables
    budget = 10_000 * n if budget is None else budget
    evals = 0

    # learning rates for self-adaptation (Schwefel / Beyer)
    tau0 = 1.0 / np.sqrt(2.0 * n)               # global learning rate
    tau = 1.0 / np.sqrt(2.0 * np.sqrt(n))       # coordinate-wise learning rate
    tau_one = 1.0 / np.sqrt(n)                  # used when there is only one sigma
    n_pairs = n * (n - 1) // 2
    beta_rot = beta_deg * np.pi / 180.0         # step size of the angle mutation (Schwefel: 5 degrees)
    if sigma_mode == "individual":
        sig_dim = n
    elif sigma_mode == "correlated":
        sig_dim = n + n_pairs                   # [ n sigmas | n(n-1)/2 angles ]
    else:
        sig_dim = 1

    def evaluate(X):
        nonlocal evals
        f = np.empty(len(X))
        for i, x in enumerate(X):
            f[i] = problem(x)
        evals += len(X)
        return f

    # --- initial parents: uniform in the box, all with the same step size ---
    X = rng.uniform(LB, UB, size=(mu, n))
    S = np.full((mu, sig_dim), sigma0)
    if sigma_mode == "correlated":
        S[:, n:] = 0.0                          # angles start at 0 (= no correlation)
    F = evaluate(X)

    while evals < budget and not problem.state.optimum_found:
        k = min(lam, budget - evals)             # never exceed the budget

        # --- recombination: build k (x, sigma) pairs from the mu parents ---
        if recomb == "none":
            idx = rng.integers(0, mu, size=k)
            Xr, Sr = X[idx], S[idx]
        elif recomb == "intermediate":
            idx = rng.integers(0, mu, size=(k, rho))
            Xr, Sr = X[idx].mean(axis=1), S[idx].mean(axis=1)
        else:  # global: every gene comes from a (possibly different) random parent
            idx = rng.integers(0, mu, size=(k, n))
            Xr = X[idx, np.arange(n)]
            if sigma_mode == "individual":
                Sr = S[idx, np.arange(n)]
            elif sigma_mode == "correlated":
                idx_a = rng.integers(0, mu, size=(k, n_pairs))
                Sr = np.hstack([S[idx, np.arange(n)], S[idx_a, n + np.arange(n_pairs)]])
            else:
                Sr = S[rng.integers(0, mu, size=k)]

        # --- mutation: sigma first (log-normal), then x ---
        if sigma_mode == "individual":
            Sm = Sr * np.exp(tau0 * rng.standard_normal((k, 1)) + tau * rng.standard_normal((k, n)))
        else:
            Sm = Sr * np.exp(tau_one * rng.standard_normal((k, 1)))
        if sigma_mode == "correlated":
            sig = Sr[:, :n] * np.exp(tau0 * rng.standard_normal((k, 1)) + tau * rng.standard_normal((k, n)))
            sig = np.clip(sig, 1e-12, 5.0)
            ang = Sr[:, n:] + beta_rot * rng.standard_normal((k, n_pairs))
            ang = (ang + np.pi) % (2.0 * np.pi) - np.pi          # keep angles in [-pi, pi]
            zT = (sig * rng.standard_normal((k, n))).T.copy()    # shape (n, k): rows are contiguous
            cT, sT = np.cos(ang).T.copy(), np.sin(ang).T.copy()
            j = 0
            for p in range(n - 1):                               # apply the n(n-1)/2 plane rotations
                for q in range(p + 1, n):
                    zp = zT[p].copy()
                    zT[p] = cT[j] * zp - sT[j] * zT[q]
                    zT[q] = sT[j] * zp + cT[j] * zT[q]
                    j += 1
            Sm = np.hstack([sig, ang])
            Xm = np.clip(Xr + zT.T, LB, UB)
        else:
            Sm = np.clip(Sm, 1e-12, 5.0)
            Xm = np.clip(Xr + Sm * rng.standard_normal((k, n)), LB, UB)
        Fm = evaluate(Xm)

        # --- selection ---
        if selection == "plus":
            Xall, Sall, Fall = np.vstack([X, Xm]), np.vstack([S, Sm]), np.concatenate([F, Fm])
        else:
            Xall, Sall, Fall = Xm, Sm, Fm
        keep = np.argsort(Fall)[:mu]
        X, S, F = Xall[keep], Sall[keep], Fall[keep]
        if len(F) < mu:                          # only possible in the very last, truncated generation
            break


def studentnumber1_studentnumber2_ES(problem):
    """Entry point required by the template (rename with the real student numbers)."""
    ES(problem, **CONFIG)


def create_problem(fid: int, dimension: int, instance: int, l=None):
    problem = get_problem(fid, dimension=dimension, instance=instance, problem_class=ProblemClass.BBOB)
    if l is not None:
        problem.attach_logger(l)
    return problem


SEED = 42
ALGO_NAME, ALGO_INFO = "evolution strategy", "Practical assignment part2 of the EA course"


def run_function(fid, dims, instances, runs, tmp_root):
    """All runs of one BBOB function; logs go to their own folder (merged afterwards)."""
    _logger = logger.Analyzer(root=tmp_root, folder_name="run", algorithm_name=ALGO_NAME,
                              algorithm_info=ALGO_INFO)
    for dim in dims:
        for inst in instances:
            p = create_problem(fid, dim, inst, _logger)
            for run in range(runs):
                # independent, reproducible seed for every (function, dimension, instance, run)
                ES(p, seed=SEED + 100_000 * fid + 1_000 * dim + 10 * inst + run, **CONFIG)
                p.reset()                      # necessary after each independent run
            p.detach_logger()
    _logger.close()                            # necessary, otherwise data is not fully written
    return fid


if __name__ == "__main__":
    # Full experiment, values taken from the slides: 24 functions, dims 2/5/20, 25 instances.
    # `python ES.py quick` runs a tiny version for testing.
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    FUNCS, DIMS, INSTANCES, RUNS = (([1, 8], [2, 5], [1, 2], 1) if quick
                                    else (range(1, 25), [2, 5, 20], range(1, 26), 1))
    out, tmp = os.path.join("data_es", "run"), "data_tmp"
    if os.path.exists(out):
        sys.exit(f"'{out}' already exists: delete or rename it first, otherwise old and new logs would be mixed.")
    shutil.rmtree(tmp, ignore_errors=True)
    with ProcessPoolExecutor() as ex:          # one process per function (functions are independent)
        futs = [ex.submit(run_function, f, list(DIMS), list(INSTANCES), RUNS, os.path.join(tmp, f"f{f}"))
                for f in FUNCS]
        for fu in futs:
            print("finished F%d" % fu.result(), flush=True)
    for f in FUNCS:                            # merge: every function has its own files, so no clashes
        shutil.copytree(os.path.join(tmp, f"f{f}", "run"), out, dirs_exist_ok=True)
    shutil.rmtree(tmp)
    print(f"done. Zip the folder '{out}' and upload it to IOHanalyzer.")