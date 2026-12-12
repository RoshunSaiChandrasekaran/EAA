# Evolutionary Algorithms — Practical Assignment Part I


## Files

| File | Purpose |
| --- | --- |
| `GA.py` | Supporting bitstring GA implementation for F18|
| `s5016045_s4981731_GA.py` | Combined GA implementation and final experiments on F18 and F23 |
| `s5016045_s4981731_tuning.py` | Hyperparameter tuning |
| `requirements.txt`| Required Python dependencies|
| `results/permutation_tuning.txt` | Hyperparameter tuning results |
| `results/permutation_final_results.txt` | Final experimental results|
| `data/run/` | F18 IOH logs |
| `data/run-1/` | F23 IOH logs |

Keep `GA.py` alongside `s5016045_s4981731_GA.py` and `s5016045_s4981731_tuning.py` in the submission directory.

## Setup

If setting up a new checkout without a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

 ## Run Hyperparameter Tuning

```bash
python s5016045_s4981731_tuning.py
```

Tuning uses seed `1`. It evaluates 12 initial configurations and advances the two highest-scoring configurations to a second stage. 
The score averages clipped, normalized fitness across both problems. The verified run used **45,560 evaluations** within the **100,000-evaluation** budget. 
The winning configuration scored **0.7685**.

The script writes its summary to `results/permutation_tuning.txt`.

## Run Final Experiments

```bash
python s5016045_s4981731_GA.py
```

The script runs 20 trials per problem on IOH instance `1`, using seeds `42` through `61` and a cap of 5,000 evaluations per trial. 
Both problems use the same tuned settings, with a population size of `150`, standard mutation with strength `1.5`, tournament size `8`, 
elitist plus survivor selection, and a crossover rate of `0.0`. F18 uses bit-flip mutation and F23 uses swap mutation.

The script writes `results/permutation_final_results.txt` beside the scripts and creates IOH logs under `data/` in the working directory. 
Running either script again overwrites its text summary. When previous log folders are present, IOH can assign new run folder names.

The tuned settings and explicit seeds are supplied by the final-experiment script. A direct call to `GA(problem)` uses the function’s own defaults.

## ZIP structure

`part1_logs.zip` contains the final IOH logs. Each benchmark has a JSON metadata file and a corresponding `.dat` file.

```text
data/
├── run/
│   ├── IOHprofiler_f18_LABS.json
│   └── data_f18_LABS/
│       └── IOHprofiler_f18_DIM50.dat
└── run-1/
    ├── IOHprofiler_f23_NQueens.json
    └── data_f23_NQueens/
        └── IOHprofiler_f23_DIM49.dat
```
## Verified results

| Problem | Runs | Mean best fitness | SD | Maximum best fitness | Mean evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| F18 LABS | 20 | 4.361045 | 0.398030 | 5.186722 | 5,000 |
| F23 N-Queens | 20 | 7.000000 | 0.000000 | 7.000000 | 102.5 |

All 20 F23 runs reached fitness `7`. All 20 F18 runs used the full 5,000-evaluation budget.

A clean rerun on macOS ARM64 with Python 3.11.3 and the pinned dependencies reproduced both saved text summaries and all four archived log files byte for byte.


## Reproducibility

The underlying GA implementation and tuning procedure were verified on macOS ARM64 (Python 3.11.3) and Ubuntu 24.04.5 LTS x86_64 (Python 3.12.3), producing identical experimental results and tuned hyperparameters.
