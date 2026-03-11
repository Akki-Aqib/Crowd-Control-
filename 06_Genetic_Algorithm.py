# ============================================================
#  TOPIC 6: GENETIC ALGORITHM (GA)
#  Application: Crowd Control in Large Events
#  Problem: Evolve optimal crowd distribution plans across
#           exits through selection, crossover, and mutation
# ============================================================

import random

random.seed(42)

# ------------------------------------------------------------------
# Venue Configuration
# ------------------------------------------------------------------
EXIT_NAMES      = ['E1', 'E2', 'E3']
EXIT_CAPACITIES = {'E1': 500, 'E2': 400, 'E3': 300}
TOTAL_CROWD     = 1000
SAFE_RATIO      = 0.80    # 80% capacity = safe threshold
POP_SIZE        = 10      # Population size
GENERATIONS     = 50      # Number of evolution cycles
MUTATION_RATE   = 0.3     # Probability of gene mutation


# ------------------------------------------------------------------
# Chromosome representation
# A chromosome = [n_E1, n_E2, n_E3] where sum ≈ TOTAL_CROWD
# ------------------------------------------------------------------

def random_chromosome():
    """
    Creates a random routing plan that sums to TOTAL_CROWD.
    Uses Dirichlet-like distribution for variety.
    """
    splits = sorted([random.randint(0, TOTAL_CROWD) for _ in range(2)])
    return [splits[0], splits[1] - splits[0], TOTAL_CROWD - splits[1]]


def fitness(chromosome):
    """
    Fitness = negative total penalty (higher = better).
    Penalizes exits that exceed safe capacity.
    Rewards balanced, under-capacity distributions.
    """
    penalty = 0
    for i, exit_name in enumerate(EXIT_NAMES):
        load     = chromosome[i]
        capacity = EXIT_CAPACITIES[exit_name]
        ratio    = load / capacity

        # Overload penalty
        if ratio > SAFE_RATIO:
            penalty += (ratio - SAFE_RATIO) * 1000
        if ratio > 1.0:
            penalty += (ratio - 1.0) * 5000   # Hard overload

        # Underuse penalty (encourage utilization)
        if ratio < 0.3:
            penalty += (0.3 - ratio) * 50

    return -penalty   # Fitness is negative penalty (maximize)


# ------------------------------------------------------------------
# Selection — Tournament Selection
# ------------------------------------------------------------------
def tournament_select(population, k=3):
    """
    Picks k random individuals, returns the fittest.
    Mimics natural selection pressure.
    """
    candidates = random.sample(population, k)
    return max(candidates, key=fitness)


# ------------------------------------------------------------------
# Crossover — Single-Point Crossover
# ------------------------------------------------------------------
def crossover(parent1, parent2):
    """
    Combines two parent plans to produce a child.
    Adjusts child so crowd totals remain TOTAL_CROWD.
    """
    point = random.randint(1, len(parent1) - 1)
    child = parent1[:point] + parent2[point:]
    # Normalize to ensure total = TOTAL_CROWD
    total = sum(child)
    if total != TOTAL_CROWD:
        diff  = TOTAL_CROWD - total
        child[0] += diff   # Adjust first exit
    return child


# ------------------------------------------------------------------
# Mutation — Random Gene Shift
# ------------------------------------------------------------------
def mutate(chromosome, mutation_rate=MUTATION_RATE):
    """
    Randomly shifts some crowd between two exits.
    Maintains total crowd count.
    """
    chromosome = chromosome[:]   # Copy
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(chromosome)), 2)
        shift = random.randint(5, 50)
        if chromosome[i] >= shift:
            chromosome[i] -= shift
            chromosome[j] += shift
    return chromosome


# ------------------------------------------------------------------
# Main Genetic Algorithm
# ------------------------------------------------------------------
def genetic_algorithm(pop_size=POP_SIZE, generations=GENERATIONS):
    """
    Full GA loop:
    1. Initialize random population
    2. Evaluate fitness
    3. Select parents via tournament
    4. Apply crossover + mutation
    5. Repeat for N generations
    6. Return best solution found
    """
    # Step 1: Initialize population
    population = [random_chromosome() for _ in range(pop_size)]

    best_chromosome = max(population, key=fitness)
    history         = []

    for gen in range(generations):
        # Step 2: Evaluate and sort
        population.sort(key=fitness, reverse=True)

        # Track best
        current_best = population[0]
        if fitness(current_best) > fitness(best_chromosome):
            best_chromosome = current_best[:]

        history.append({
            'gen':       gen + 1,
            'best_fit':  fitness(current_best),
            'best_plan': current_best[:]
        })

        # Step 3: Elitism — keep top 2 unchanged
        new_population = population[:2]

        # Step 4: Fill rest via selection + crossover + mutation
        while len(new_population) < pop_size:
            parent1 = tournament_select(population)
            parent2 = tournament_select(population)
            child   = crossover(parent1, parent2)
            child   = mutate(child)
            new_population.append(child)

        population = new_population

    return best_chromosome, history


# ------------------------------------------------------------------
# Utility: Display routing plan
# ------------------------------------------------------------------
def display_plan(label, chromosome):
    print(f"\n  [{label}]")
    for i, exit_name in enumerate(EXIT_NAMES):
        load     = chromosome[i]
        capacity = EXIT_CAPACITIES[exit_name]
        ratio    = load / capacity * 100
        bar      = '█' * int(ratio / 5)
        status   = "✓ SAFE" if ratio <= 80 else "✗ OVER"
        print(f"    {exit_name}: {load:4d} people  |  "
              f"{ratio:5.1f}% capacity  {bar:<16}  {status}")
    total   = sum(chromosome)
    fit_val = fitness(chromosome)
    print(f"    Total: {total} people  |  Fitness: {fit_val:.2f}")


# ------------------------------------------------------------------
# DEMO RUNS
# ------------------------------------------------------------------
if __name__ == "__main__":

    print("=" * 65)
    print("  CROWD CONTROL — GENETIC ALGORITHM")
    print("=" * 65)

    # --- Show initial random population ---
    print("\n[INITIAL POPULATION — Sample of 5 Random Plans]")
    sample_pop = [random_chromosome() for _ in range(5)]
    for i, chrom in enumerate(sample_pop):
        fit = fitness(chrom)
        plan = dict(zip(EXIT_NAMES, chrom))
        print(f"  Plan {i+1}: {plan}  Fitness: {fit:.2f}")

    # --- Run GA ---
    print("\n[RUNNING GENETIC ALGORITHM ...]")
    best, history = genetic_algorithm()
    print("  Done.")

    # --- Show evolution progress ---
    print("\n[EVOLUTION PROGRESS — Every 10 Generations]")
    print(f"  {'Gen':>4}  {'Best Fitness':>14}  {'Plan (E1,E2,E3)'}")
    for snap in history[::10]:
        plan_str = str(snap['best_plan'])
        print(f"  {snap['gen']:>4}  {snap['best_fit']:>14.2f}  {plan_str}")

    # Last generation
    last = history[-1]
    print(f"  {last['gen']:>4}  {last['best_fit']:>14.2f}  {str(last['best_plan'])}")

    # --- Final optimized plan ---
    display_plan("BEST ROUTING PLAN (after GA)", best)

    # --- Verify totals ---
    print(f"\n[VERIFICATION]")
    print(f"  Total crowd routed : {sum(best)}")
    print(f"  Expected           : {TOTAL_CROWD}")
    print(f"  Fitness score      : {fitness(best):.2f}  (0 = no congestion)")

    print("\n" + "=" * 65)
    print("  GA mimics natural evolution: selection, crossover,")
    print("  mutation over many generations to find optimal plans.")
    print("  Handles complex, non-linear optimization landscapes.")
    print("=" * 65)
