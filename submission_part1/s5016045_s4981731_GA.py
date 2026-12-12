"""
Implement and validate F23 permutation coding
Random permutations -> eval through IOH ->
        select parents, crossover, mutation, evalute child -> keep best parent + child -> repeat until optimum or eval lim
"""

import numpy as np

from GA import GA as bitstring_GA
from GA import create_problem
from pathlib import Path
from contextlib import redirect_stdout

def decode(permutation):
    # convert column positions into 2d binary board
    size = len(permutation)
    board = np.zeros(size * size, dtype=int)

    # convert to idx
    for row, column in enumerate(permutation):
        board[row * size + column] = 1

    return board.tolist()

def init_population(pop_size, board_size, rng):
    # pop_size = no. of candidates in population
    # creating board with 1 queen in each rowxcol
    return np.array([rng.permutation(board_size) for _ in range(pop_size)])


def swap_mutation(individual,mutation_strength,rng,force_flip=True,mutation_type="standard",beta=2.0,):
    # preserve valid permutation and apply rand. swaps
    #make sure to not modify existing population
    child = individual.copy()
    size = len(child)

    if mutation_type == "heavy":
        # Heavy mutation samples the number of swaps from a power law
        counts = np.arange(1, size // 2 + 1)
        probabilities = counts.astype(float) ** (-beta)
        probabilities /= probabilities.sum()
        n_swaps = int(rng.choice(counts, p=probabilities))
    else:
        n_swaps = rng.poisson(mutation_strength)
        if force_flip:
            n_swaps = max(1, n_swaps)

    for _ in range(n_swaps):
        a, b = rng.choice(size, size=2, replace=False)
        child[a], child[b] = child[b], child[a]

    return child

def order_crossover(parent1, parent2, rng):
    # combine 2 parents
    size = len(parent1)
    start, end = np.sort(rng.choice(size + 1, size=2, replace=False))

    # copy from parent 1
    child = np.full(size, -1, dtype=int)
    child[start:end] = parent1[start:end]

    # fill remaining
    position = end % size

    # skip values inherited from 1 of the parent
    for i in range(size):
        value = parent2[(end + i) % size]

        if value not in child:
            while child[position] != -1:
                position = (position + 1) % size

            child[position] = value
            position = (position + 1) % size

    return child


def GA(problem, pop_size=100, mutation_strength=1.0,
       crossover_rate=0.6, tournament_size=8,
       crossover_type="uniform", survivor="plus",
       force_flip=True, mutation_type="standard", beta=2.0,
       max_evals=5000, seed=None, encoding="permutation"):

    # F18 keeps the original GA
    if problem.meta_data.problem_id != 23 or encoding == "bitstring":
        return bitstring_GA(
            problem,
            pop_size=pop_size,
            mutation_strength=mutation_strength,
            crossover_rate=crossover_rate,
            tournament_size=tournament_size,
            crossover_type=crossover_type,
            survivor=survivor,
            force_flip=force_flip,
            mutation_type=mutation_type,
            beta=beta,
            max_evals=max_evals,
            seed=seed,
        )

    rng = np.random.default_rng(seed)
    n = problem.meta_data.n_variables
    board_size = int(np.sqrt(n))
    evaluations = 0

    if board_size * board_size != n:
        raise ValueError("The board must be square.")

    def evaluate(individual):
        nonlocal evaluations
        evaluations += 1
        return problem(decode(individual))

    # population -> candidates
    # fitness -> corresponding score
    # Evaluate candidates until EITHER the population is evaluated, the budget is exhausted, or the optimum is found
    population = init_population(pop_size, board_size, rng)
    fitness = np.full(pop_size, -np.inf)

    for i in range(pop_size):
        if evaluations >= max_evals or problem.state.optimum_found:
            return

        fitness[i] = evaluate(population[i])

    def tournament():
        indices = rng.integers(0, len(population), size=tournament_size)
        best = indices[np.argmax(fitness[indices])]
        return population[best]

    while evaluations < max_evals and not problem.state.optimum_found:
        offspring = []
        offspring_fitness = []

        if survivor == "generational":
            best = np.argmax(fitness)
            offspring.append(population[best].copy())
            offspring_fitness.append(fitness[best])

        while (len(offspring) < pop_size and evaluations < max_evals and not problem.state.optimum_found):
            parent1 = tournament()
            parent2 = tournament()

            # Order crossover replaces uniform crossover for permutations.
            if rng.random() < crossover_rate:
                child = order_crossover(parent1, parent2, rng)
            else:
                child = parent1.copy()

            child = swap_mutation(child, mutation_strength, rng,force_flip, mutation_type, beta,)

            offspring.append(child)
            offspring_fitness.append(evaluate(child))

        offspring = np.array(offspring)
        offspring_fitness = np.array(offspring_fitness)

        if survivor == "plus":
            combined = np.vstack([population, offspring])
            combined_fitness = np.concatenate([fitness, offspring_fitness])

            #keep = np.argsort(-combined_fitness)[:pop_size]
            keep = np.argsort(-combined_fitness, kind="stable")[:pop_size]
            population = combined[keep]
            fitness = combined_fitness[keep]

        else:
            population = offspring
            fitness = offspring_fitness


if __name__ == "__main__":

    results_folder = Path(__file__).resolve().parent / "results"
    results_folder.mkdir(exist_ok=True)

    output = results_folder / "permutation_final_results.txt"

    with output.open("w", encoding="utf-8") as file:
        with redirect_stdout(file):
            HP = dict(
                pop_size=150,
                mutation_strength=1.5,
                crossover_rate=0.0,
                tournament_size=8,
                crossover_type="uniform",
                survivor="plus",
                force_flip=True,
                mutation_type="standard",
                beta=2.0,
            )

            print("Hyperparameters:", HP)

            for fid, dimension in [(18, 50), (23, 49)]:
                problem, logger = create_problem(
                    dimension=dimension,
                    fid=fid
                )

                results = []
                evaluation_counts = []

                try:
                    for run in range(20):
                        GA(problem, seed=42 + run, max_evals=5000, **HP)

                        best = problem.state.current_best.y
                        evaluations = problem.state.evaluations

                        results.append(best)
                        evaluation_counts.append(evaluations)

                        print(f"F{fid}, run {run + 1}: "
                              f"best={best:.4f}, evaluations={evaluations}")

                        problem.reset()

                finally:
                    logger.close()

                print(f"F{fid} mean/std/max:",
                      np.mean(results),
                      np.std(results),
                      np.max(results))

                print("Mean evaluations:", np.mean(evaluation_counts))

                if fid == 23:
                    print("Runs reaching 7:",
                          sum(value == 7 for value in results), "/ 20")

                print()


    print(output.read_text())
    print("Saved to:", output)
