# ============================================================
#  TOPIC 3: SIMULATED ANNEALING (SA)
#  Application: Crowd Control in Large Events
#  Problem: Optimally distribute crowd flow across exits
#           to minimize congestion at all exits
# ============================================================

import math
import random

random.seed(42)   # For reproducible results

# ------------------------------------------------------------------
# Venue Configuration
# ------------------------------------------------------------------
EXIT_CAPACITIES = {
    'E1': 500,
    'E2': 400,
    'E3': 300
}

TOTAL_CROWD = 1000       # Total people to evacuate
SAFE_THRESHOLD = 0.80    # 80% of capacity is the safety limit


# ------------------------------------------------------------------
# Cost Function — measures total congestion penalty
# ------------------------------------------------------------------
def cost(routes):
    """
    Calculates congestion penalty for a routing assignment.
    Penalty increases steeply whenever an exit exceeds 80% capacity.
    Lower cost = better (less congested) distribution.
    """
    penalty = 0.0
    for exit_name, load in routes.items():
        capacity = EXIT_CAPACITIES[exit_name]
        ratio    = load / capacity
        if ratio > SAFE_THRESHOLD:
            penalty += (ratio - SAFE_THRESHOLD) * 1000
        # Extra heavy penalty for extreme overload
        if ratio > 1.0:
            penalty += (ratio - 1.0) * 5000
    return penalty


# ------------------------------------------------------------------
# Perturbation — generate a neighboring solution
# ------------------------------------------------------------------
def perturb(routes):
    """
    Creates a neighboring routing state by shifting a small
    fraction of crowd from one exit to another.
    """
    new_routes = routes.copy()
    exits      = list(new_routes.keys())
    a, b       = random.sample(exits, 2)
    amount     = random.randint(5, 40)   # Shift 5–40 people

    if new_routes[a] >= amount:
        new_routes[a] -= amount
        new_routes[b] += amount
    return new_routes


# ------------------------------------------------------------------
# Simulated Annealing Optimizer
# ------------------------------------------------------------------
def simulated_annealing(initial_routes, T=1000.0, cooling=0.95,
                         min_T=0.1, max_iter=5000):
    """
    SA optimization loop.

    Args:
        initial_routes : dict  {exit: people_count}
        T              : float Initial temperature (exploration)
        cooling        : float Cooling rate per iteration (0 < r < 1)
        min_T          : float Stop when temperature drops below this
        max_iter       : int   Hard cap on iterations

    Returns:
        best_routes    : dict  Optimized routing assignment
        history        : list  Cost at each iteration (for analysis)
    """
    current = initial_routes.copy()
    best    = current.copy()
    history = []
    iteration = 0

    while T > min_T and iteration < max_iter:
        neighbor = perturb(current)
        delta    = cost(neighbor) - cost(current)

        # Accept if better, or probabilistically if worse
        if delta < 0 or random.random() < math.exp(-delta / T):
            current = neighbor

        # Track the global best
        if cost(current) < cost(best):
            best = current.copy()

        history.append(cost(current))
        T         *= cooling
        iteration += 1

    return best, history


# ------------------------------------------------------------------
# Utility: Print routing summary
# ------------------------------------------------------------------
def print_routing_summary(label, routes):
    print(f"\n  [{label}]")
    total = sum(routes.values())
    for exit_name, load in sorted(routes.items()):
        cap   = EXIT_CAPACITIES[exit_name]
        ratio = load / cap * 100
        bar   = '█' * int(ratio / 5)
        status = "✓ SAFE" if ratio <= 80 else "✗ OVER"
        print(f"    {exit_name}: {load:4d} people  |  {ratio:5.1f}% capacity  {bar}  {status}")
    print(f"    Total routed : {total}  |  Cost : {cost(routes):.2f}")


# ------------------------------------------------------------------
# DEMO RUNS
# ------------------------------------------------------------------
if __name__ == "__main__":

    print("=" * 65)
    print("  CROWD CONTROL — SIMULATED ANNEALING OPTIMIZATION")
    print("=" * 65)

    # --- Scenario 1: Badly balanced initial assignment ---
    print("\n[SCENARIO 1]  Unbalanced Initial Routing")
    initial_1 = {'E1': 600, 'E2': 300, 'E3': 100}
    print_routing_summary("Initial (Unbalanced)", initial_1)

    best_1, hist_1 = simulated_annealing(initial_1)
    print_routing_summary("After SA Optimization", best_1)

    # --- Scenario 2: All crowd directed to one exit ---
    print("\n[SCENARIO 2]  All Crowd at One Exit")
    initial_2 = {'E1': 900, 'E2': 60, 'E3': 40}
    print_routing_summary("Initial (Single Exit)", initial_2)

    best_2, hist_2 = simulated_annealing(initial_2)
    print_routing_summary("After SA Optimization", best_2)

    # --- Scenario 3: Near-optimal start ---
    print("\n[SCENARIO 3]  Near-Optimal Starting Point")
    initial_3 = {'E1': 390, 'E2': 310, 'E3': 300}
    print_routing_summary("Initial (Near-Optimal)", initial_3)

    best_3, hist_3 = simulated_annealing(initial_3)
    print_routing_summary("After SA Optimization", best_3)

    # --- Convergence summary ---
    print("\n[CONVERGENCE ANALYSIS]")
    for label, hist in [("Scenario 1", hist_1),
                        ("Scenario 2", hist_2),
                        ("Scenario 3", hist_3)]:
        first  = hist[0]   if hist else 0
        last   = hist[-1]  if hist else 0
        best_c = min(hist) if hist else 0
        print(f"  {label}: Start Cost={first:.1f}  "
              f"Final Cost={last:.1f}  Best Cost={best_c:.1f}  "
              f"Iterations={len(hist)}")

    print("\n" + "=" * 65)
    print("  SA explores solution space by accepting occasional")
    print("  worse solutions — escaping local optima.")
    print("  Cooling schedule: T *= 0.95 per iteration")
    print("  Acceptance prob : P = e^(-delta/T)")
    print("=" * 65)
