# Evolutionary Algorithms — Practical Assignment Part I

## Current version

The project solves F18/LABS (50 bits) and F23/N-Queens (a 7 × 7 board).

- F18 uses the original bitstring GA in `GA.py`.
- F23 uses the permutation GA in `f23.py`. Each permutation places one queen in every row and column; IOH evaluates the decoded 49-bit board.
- Both problems use one shared tuned hyperparameter configuration.

## Files

| File | Purpose |
| --- | --- |
| `GA.py` | Original bitstring GA; required by `f23.py` for F18 |
| `f23.py` | Permutation helpers, combined GA entry point, and final experiments on both problems |
| `ptuning.py` | Tunes the combined algorithm by importing `GA` from `f23.py` |
| `tuning.py` | Original bitstring baseline tuning procedure |
| `results/permutation_tuning.txt` | Automatically saved tuning output |
| `results/permutation_final_results.txt` | Automatically saved final experiment output |

Keep `GA.py` alongside `f23.py`: it is a runtime dependency. The current tuning filename is lowercase `ptuning.py`.

## Setup

From the repository folder:

```bash
cd /Users/jo/Projects/EA
source venv/bin/activate
python -m pip install numpy ioh
```

If setting up a new checkout without a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install numpy ioh
```

## Run tuning

```bash
python ptuning.py
```

The script tests 12 configurations, keeps the best two, then evaluates those more extensively. It uses tuning seed 1 and averages clipped normalized fitness across both problems. The scheduled maximum is 88,000 evaluations, below the 100,000 limit; early stopping reduces actual use.

Output is saved automatically to:

```text
results/permutation_tuning.txt
```

The recorded run used **45,663 evaluations** and selected:

```python
HP = dict(
    pop_size=150,
    mutation_strength=2.0,
    crossover_rate=0.3,
    tournament_size=8,
    crossover_type="uniform",
    survivor="plus",
    force_flip=True,
    mutation_type="standard",
    beta=1.5,
)
```

Tuning does not automatically update `HP` in `f23.py`. If the winner changes, copy its complete dictionary into the experiment block before evaluating it.

For F23, crossover is order crossover despite the shared `crossover_type="uniform"` setting, which applies to F18. Standard mutation uses bit flips on F18 and swaps on F23. `beta` is inactive when standard mutation is selected.

## Run the final experiments

```bash
python f23.py
```

This runs 20 trials per problem using seeds 42–61 and at most 5,000 evaluations per trial. Initial population evaluations count toward the budget. Runs stop early when IOH reports the optimum.

Output is saved automatically to:

```text
results/permutation_final_results.txt
```

The scripts create `results/` when needed, overwrite their corresponding output file, and display the saved output after finishing. These text files are summaries, not IOHanalyzer logs.

## Reproduced results

| Algorithm | F18 mean ± standard deviation | F23 mean ± standard deviation |
| --- | --- | --- |
| Tuned bitstring baseline | 4.205218 ± 0.365341 | 6.85 ± 0.357071 |
| Re-tuned combined version | 4.255527 ± 0.327272 | 7.0 ± 0.0 |

Combined-version details:

- F18 maximum fitness: 5.020080321285141; every run used 5,000 evaluations.
- F23 reached fitness 7 in 20/20 runs.
- F23 mean evaluations: 122.6; maximum: 397.
- Fourteen F23 runs found the optimum during initialization, before crossover or mutation.

The F23 experiment supports the benefit of the permutation representation. It does not isolate the effects of crossover and mutation. The small F18 mean increase alone is insufficient evidence of a meaningful improvement.

The final experiments have been rerun and reproduced the recorded results. Renaming and packaging still need verification.

## Remaining work

### Required for the team submission

- [ ] Agree on the final algorithm version with the teammate.
- [ ] Prepare `studentnumber1_studentnumber2_GA.py` and the required `studentnumber1_studentnumber2_GA` entry point, replacing placeholders with actual student numbers.
- [ ] Prepare `studentnumber1_studentnumber2_tuning.py` and update its import and function call to the final GA entry point.
- [ ] Include all supporting Python dependencies, or consolidate the implementation. Do not omit the original bitstring GA while the combined version imports it.
- [ ] Ensure the default final configuration matches the saved tuning winner.
- [ ] Test both final scripts from a separate submission folder using only the files intended for upload.
- [ ] Confirm the final results match the report and saved outputs.
- [ ] Complete the scientific report: algorithm design, tuning, experimental settings, baseline comparison, results, and limitations.
- [ ] Upload the team's code and report in the course's required format.
