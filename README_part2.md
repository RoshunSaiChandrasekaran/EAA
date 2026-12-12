# Practical Assignment Part II: Evolution Strategy on BBOB

Goal (from the slides): implement an Evolution Strategy, run it on all **24 BBOB functions** in dimensions **2, 5 and 20** on **25 instances** with a budget of **10,000·n evaluations**, and report the algorithm, its settings, the results, a **fixed-target ERT plot for the 24 functions in 20-D**, and an **ECDF curve** over all functions, dimensions and instances.

Final configuration: **(μ + λ)-ES with correlated mutation and intermediate recombination, μ=15, λ=100, σ₀=1.0, ρ=2, β=5°.** It is stored as `CONFIG` in `ES.py`.

---

## 1. Files

| File | What it does | Submit? |
|---|---|---|
| `ES.py` | The ES (`ES(...)`), the template entry point `studentnumber1_studentnumber2_ES(problem)`, `create_problem`, and the **final experiment** in `__main__` (24 functions x dims 2/5/20 x 25 instances, parallel over functions, IOH logs merged into `data/run`) | **Yes** (rename the entry function and the file with the student numbers) |
| `compare.py` | Design comparison: runs variants (selection x step-size mode x recombination) on identical seeds and prints average rank and mean log10 gap per function group. Writes `results/compare_dim<n>.csv`. Usage: `python compare.py` (dim 5), `python compare.py 20` | Supporting file |
| `tune.py` | Tuning of μ, λ, σ₀, ρ, β for the chosen design. Stage 1 is a random search (41 configs, instances 1 to 3), stage 2 re-runs the top configs and the default on held-out instances 11 to 15. Usage: `python tune.py` (or `python tune.py quick`) | Supporting file |
| `confirm.py` | Confirms the tuning result on **fresh instances 16 to 25**, dims 2/5/20, with a Wilcoxon test against the default. Imports `tune.py` | Supporting file |
| `analyze.py` | Wilcoxon tests on `results/compare_dim*.csv` (correlated vs individual, top two candidates). The code is in the chat history, so save it as `analyze.py` if it isn't in the folder yet | Supporting file |
| `README_part2.md` | This file | No |

The supporting files are not part of the algorithm, but the report quotes their results. Mention in the report which file produced which table, and include them so a grader can reproduce the numbers. Check the Brightspace instructions in case only the ES file may be submitted.

Requirements: `pip install ioh numpy scipy pandas` (scipy and pandas only for `confirm.py` and `analyze.py`).

## 2. The algorithm (`ES.py`)

Generational ES (Algorithm 1 in the slides), minimisation, search space [-5, 5]^n, positions clipped to the box.

- **Representation:** each individual has x (n values) plus strategy parameters. For `sigma_mode="correlated"` these are n step sizes σ and n(n-1)/2 rotation angles α (10 in 5-D, 190 in 20-D). Angles start at 0, so the search starts uncorrelated.
- **Recombination** (applied to x and to the strategy parameters): `none`, `intermediate` (mean of ρ random parents) or `global` (each gene from a random parent).
- **Mutation:** σ is mutated log-normally, σ_i' = σ_i · exp(τ₀·N(0,1) + τ·N_i(0,1)) with τ₀ = 1/√(2n), τ = 1/√(2√n). Angles are mutated additively with step β = 5° and wrapped to [-π, π]. The mutation vector is σ ⊙ N(0,1), then rotated through all n(n-1)/2 planes. The other modes are `one` (single σ) and `individual` (σ per coordinate).
- **Selection:** `comma` (μ, λ) or `plus` (μ + λ).
- **Budget:** 10,000·n evaluations by default, never exceeded; stops early when the optimum is reached (`problem.state.optimum_found`).
- **Reproducibility:** every (function, dimension, instance, run) has its own fixed seed `SEED + 100000·fid + 1000·dim + 10·inst + run`. Two runs of the final experiment produced byte-identical logs.

## 3. What we did, and what we found

### Step 1: design comparison (`compare.py`)
12 variants on 3 instances (1 run each), then 8 variants on 10 instances x 3 runs. All 24 functions, dims 5 and 20. Ranks are only comparable within the same table.

First table (12 variants, no correlated mutation):
- **Recombination helps:** all four "none" variants are in the bottom 6 in both dimensions (worst in 20-D, ranks 8.8 and 9.3 of 12).
- **Individual σ's help on separable functions (F1-5):** about -4.5 vs -2.5 mean log10 gap in 5-D, and -4.3 vs -1.6 in 20-D.
- The weakest group was **F10-14** (ill-conditioned unimodal), where the axis-parallel mutation cannot follow rotated directions. That motivated adding correlated mutation.

Second table (8 variants, with correlated mutation), average rank:

| Variant | 5-D | 20-D |
|---|---|---|
| plus / correlated / intermediate | **3.33** | 4.17 |
| comma / correlated / global | 4.42 | **3.38** |
| comma / correlated / intermediate | 4.58 | 3.71 |
| plus / individual / intermediate | 4.00 | 5.67 |
| comma / individual / intermediate | 4.92 | 4.50 |
| comma / individual / global | 5.71 | 4.83 |
| plus / one / global | 4.67 | 5.08 |
| plus / correlated / global | 4.38 | 4.67 |

### Step 2: significance tests (`analyze.py`, Wilcoxon over the 24 functions)
- **Correlated beats individual σ's in all 6 matched pairs; 5 of 6 have p < 0.05.** Only 5-D comma/intermediate has p = 0.149. With 6 tests, a Bonferroni threshold of about 0.008 leaves three clearly supported: 20-D plus/intermediate (p = 0.001), 20-D comma/global (p = 0.002) and 5-D comma/global (p = 0.004). The 5-D comma/global effect is tiny (mean diff -0.06 log10), while the typical effect is about -0.5 log10 (about 3x smaller gaps).
- **Top two candidates:** plus/correlated/intermediate vs comma/correlated/global is better in 5-D (p = 0.014, mean diff -1.26, but only 14/24 wins, mostly F6-9) and tied in 20-D (p = 0.59). So the design is **plus / correlated / intermediate**.

### Step 3: tuning (`tune.py`)
41 configurations (the default plus 40 random) for μ, λ, σ₀, ρ, β on instances 1 to 3. The default ranked first in stage 1. In stage 2 (held-out instances 11 to 15), config #18 (μ=15, λ=200, σ₀=0.5, ρ=3) "won" with average rank 2.56 vs 2.94 for the default, and a mean log10 gap of -1.95 vs -1.86. Its rank change from 3rd to 1st is typical selection noise.

### Step 4: confirmation (`confirm.py`)
Default vs #18 vs #11 on fresh instances 16 to 25, dims 2/5/20:

| Config | Avg rank | Mean log10 gap | dim 2 | dim 5 | dim 20 |
|---|---|---|---|---|---|
| **default** | **1.74** | **-3.38** | -6.30 | -2.62 | -1.22 |
| #18 | 2.07 | -3.34 | -6.17 | -2.73 | -1.12 |
| #11 | 2.19 | -3.26 | -5.84 | -2.71 | -1.24 |

#18 vs default: p = 0.916. #11 vs default: p = 0.309. The pre-set rule was to switch only if a candidate beat the default with p < 0.05, so **the default stays**.

**Conclusion for the report:** the design choices (recombination, correlated mutation, plus selection) matter, but the numeric parameters barely do within the tested ranges (μ 5 to 50, λ 30 to 400, σ₀ 0.5 to 3, ρ 2 to 5, β 2 to 10 degrees).

### Known limitations (state them honestly in the report)
- F20-24 (weak-structure multimodal) stay unsolved in 20-D for every variant. A restart strategy or a population that grows with each restart would be the natural next step, but we did not implement one.
- F10-14 improved with correlated mutation but are not solved in 20-D. Learning 190 angles within 200,000 evaluations is slow.
- One configuration is used for all dimensions, as the assignment asks. Scaling μ and λ with n was not tested.
- The design comparison used 10 instances x 3 runs, so close rankings (the top three differ by about 0.4 rank points) are not separable.

## 4. Next steps

### A. Final benchmark run (done; verify it before moving on)
1. In a clean folder (no `data/`), `python ES.py` should end with `done`. Check that `data/run` has one JSON per function (24) and, inside each, scenarios for dimensions 2, 5, 20 with 25 runs each.
2. Zip the folder `data/run`.

### B. Plots (IOHanalyzer, https://iohanalyzer.liacs.nl)
Upload the zip. The menu names may differ slightly, so adjust as needed.
1. **Fixed-target ERT, all 24 functions in 20-D:** select dimension 20 and all 24 functions, and open the ERT view (expected running time against the target value, "fixed-target"). One panel per function is the expected layout (see slide 9). Export the figure.
2. **ECDF across all functions, dimensions and instances:** select all functions and all dimensions, and open the ECDF (empirical cumulative distribution) view. Aggregate over all of them, as in slide 10. Export the figure.
3. Keep both figures as images for the report, and note the targets and settings used in IOHanalyzer, because the figure captions must say them.

### C. Report (template needed)
Required content: details of the ES, settings, the one suggested configuration, the two plots, and observations and analysis (algorithm performance, problem features, interesting findings). Suggested structure:
1. Algorithm: the design options and the final configuration (Section 2 above).
2. Experimental setup: functions, dimensions, instances, budget, seeds.
3. Design study: the second table in Step 1 plus the Wilcoxon results in Step 2. Also the "no recombination" ablation.
4. Tuning: Steps 3 and 4. State plainly that tuning did not improve on the default.
5. Results: the two IOHanalyzer plots, with discussion by BBOB function group (separable, low and high conditioning, multimodal).
6. Limitations (the list above).
Every number in the report must be one the code prints. Plagiarism over 30% gives 0.

### D. Packaging
- Rename the entry function to `studentnumber1_studentnumber2_ES` and the file to `studentnumber1_studentnumber2_ES.py`.
- Keep `compare.py`, `tune.py` and `confirm.py` as supporting files. They import `ES`, so update the import line when renaming.
- **Test from an empty folder** with only the submission files: `python <file>.py quick` must run without errors.
- Reproduce once on a **second machine** and compare a few numbers, as in Part I. A mismatch between the report and the graders' run gives 0 on code reproducibility.

### E. Open questions (TA or Brightspace)
1. The template says `dimension = 10`, `budget = 50000`, one function and `instance=1`, while the slide says dims 2/5/20, 25 instances and 10,000·n evaluations. We followed the slide. Confirm.
2. Are all components on the "What to play" slide mandatory, or may a subset be implemented? We implemented all: one σ, individual σ, correlated mutation; intermediate and global recombination; (μ,λ) and (μ+λ).
3. Is it fine to submit the supporting scripts (`compare.py`, `tune.py`, `confirm.py`, `analyze.py`) next to the ES file?
4. The new deadline, after the extension.
