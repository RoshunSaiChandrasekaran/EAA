"""Generational Evolution Strategy for the BBOB suite (minimisation, x in [-5, 5]^n).

Design options (these are the "what to play" choices of the assignment):
  sigma_mode : "one"        -> a single step size per individual
               "individual" -> one step size per coordinate (self-adaptive)
  recomb     : "none" | "intermediate" | "global"   (applied to x and to sigma)
  selection  : "comma" -> (mu, lambda)      "plus" -> (mu + lambda)
"""
import numpy as np
from ioh import get_problem, logger, ProblemClass

LB, UB = -5.0, 5.0

# Default configuration (to be replaced by the winner of the comparison experiments)
CONFIG = dict(mu=15, lam=100, sigma_mode="individual", recomb="intermediate",
              selection="comma", sigma0=1.0, rho=2)


def ES(problem, mu=15, lam=100, sigma_mode="individual", recomb="intermediate",
       selection="comma", sigma0=1.0, rho=2, budget=None, seed=None):
    rng = np.random.default_rng(seed)
    n = problem.meta_data.n_variables
    budget = 10_000 * n if budget is None else budget
    evals = 0

    # learning rates for self-adaptation (Schwefel / Beyer)
    tau0 = 1.0 / np.sqrt(2.0 * n)               # global learning rate
    tau = 1.0 / np.sqrt(2.0 * np.sqrt(n))       # coordinate-wise learning rate
    tau_one = 1.0 / np.sqrt(n)                  # used when there is only one sigma
    sig_dim = n if sigma_mode == "individual" else 1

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
            if sig_dim == n:
                Sr = S[idx, np.arange(n)]
            else:
                Sr = S[rng.integers(0, mu, size=k)]

        # --- mutation: sigma first (log-normal), then x ---
        if sigma_mode == "individual":
            Sm = Sr * np.exp(tau0 * rng.standard_normal((k, 1)) + tau * rng.standard_normal((k, n)))
        else:
            Sm = Sr * np.exp(tau_one * rng.standard_normal((k, 1)))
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


if __name__ == "__main__":
    # Full experiment, values taken from the slides (24 functions, dims 2,5,20, 25 instances)
    SEED = 42
    FUNCS, DIMS, INSTANCES, RUNS = range(1, 25), [2, 5, 20], range(1, 26), 1   # slide: dims 2,5,20; 25 instances
    _logger = logger.Analyzer(root="data", folder_name="run",
                              algorithm_name="evolution strategy",
                              algorithm_info="Practical assignment part2 of the EA course")
    for fid in FUNCS:
        for dim in DIMS:
            for inst in INSTANCES:
                p = create_problem(fid, dim, inst, _logger)
                for run in range(RUNS):
                    ES(p, seed=SEED + 1000 * run + inst, **CONFIG)
                    p.reset()
                p.detach_logger()
    _logger.close()
