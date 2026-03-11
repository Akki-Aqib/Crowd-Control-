# ============================================================
#  TOPIC 7: UNIFORM COST SEARCH (UCS)
#  Application: Crowd Control in Large Events
#  Problem: Find the minimum COST (distance/time) evacuation
#           route — not just fewest hops
# ============================================================

import heapq

# ------------------------------------------------------------------
# Weighted Venue Graph  {node: [(neighbor, cost), ...]}
# Cost = corridor length in metres (realistic distances)
# ------------------------------------------------------------------
graph = {
    'G1': [('C1', 20)],
    'G2': [('C2', 25)],
    'G3': [('C3', 15)],
    'C1': [('G1', 20), ('H1', 35), ('C2', 40)],
    'C2': [('G2', 25), ('C1', 40), ('H2', 50), ('C3', 30)],
    'C3': [('G3', 15), ('C2', 30), ('H2', 25)],
    'H1': [('C1', 35), ('E1', 20), ('S1', 15)],
    'H2': [('C2', 50), ('C3', 25), ('E2', 20)],
    'S1': [('H1', 15), ('H2', 30), ('E3', 10)],
    'E1': [('H1', 20)],
    'E2': [('H2', 20)],
    'E3': [('S1', 10)]
}

exits = ['E1', 'E2', 'E3']


# ------------------------------------------------------------------
# UCS: Minimum cost path to a specific goal
# ------------------------------------------------------------------
def ucs(graph, start, goal):
    """
    Uniform Cost Search — always expands the node with the
    lowest accumulated path cost g(n).

    Priority queue: (cumulative_cost, node, path)
    Guarantees the OPTIMAL (minimum cost) solution.

    Returns (cost, path, nodes_explored).
    """
    pq      = [(0, start, [start])]   # (cost, node, path)
    visited = {}                       # node → best known cost

    while pq:
        cost, node, path = heapq.heappop(pq)

        # Skip if we already found a cheaper path here
        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost

        if node == goal:
            return cost, path, len(visited)

        for neighbor, weight in graph.get(node, []):
            new_cost = cost + weight
            if neighbor not in visited or visited.get(neighbor, float('inf')) > new_cost:
                heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))

    return float('inf'), None, len(visited)


# ------------------------------------------------------------------
# UCS: Find cheapest path to any exit
# ------------------------------------------------------------------
def ucs_nearest_exit(graph, start, exits):
    """
    UCS to find the minimum-cost route to ANY exit.
    Terminates as soon as the first exit is reached
    (which is guaranteed to be the cheapest exit route).
    """
    pq      = [(0, start, [start])]
    visited = {}

    while pq:
        cost, node, path = heapq.heappop(pq)

        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost

        if node in exits:
            return cost, path, len(visited)

        for neighbor, weight in graph.get(node, []):
            new_cost = cost + weight
            if visited.get(neighbor, float('inf')) > new_cost:
                heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))

    return float('inf'), None, len(visited)


# ------------------------------------------------------------------
# UCS: Find costs to ALL exits (full cost map)
# ------------------------------------------------------------------
def ucs_all_exits(graph, start, exits):
    """
    Runs UCS to completion, returning costs to every exit.
    Useful for comparing all evacuation options.
    """
    pq      = [(0, start, [start])]
    visited = {}
    results = {}

    while pq:
        cost, node, path = heapq.heappop(pq)

        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost

        if node in exits:
            results[node] = (cost, path)

        if len(results) == len(exits):
            break   # All exits found

        for neighbor, weight in graph.get(node, []):
            new_cost = cost + weight
            if visited.get(neighbor, float('inf')) > new_cost:
                heapq.heappush(pq, (new_cost, neighbor, path + [neighbor]))

    return results


# ------------------------------------------------------------------
# DEMO RUNS
# ------------------------------------------------------------------
if __name__ == "__main__":

    print("=" * 62)
    print("  CROWD CONTROL — UNIFORM COST SEARCH (UCS)")
    print("=" * 62)

    # --- Test 1: UCS path between specific pairs ---
    print("\n[TEST 1] UCS — Minimum Cost Paths")
    test_cases = [('G1', 'E1'), ('G1', 'E2'), ('G2', 'E3'),
                  ('G3', 'E1'), ('H2', 'E3')]
    for src, dst in test_cases:
        cost, path, n_exp = ucs(graph, src, dst)
        if path:
            print(f"  {src} → {dst}  |  Cost: {cost}m  "
                  f"|  Path: {' → '.join(path)}  "
                  f"|  Nodes explored: {n_exp}")
        else:
            print(f"  {src} → {dst}: No path found.")

    # --- Test 2: Cheapest exit from each gate ---
    print("\n[TEST 2] Cheapest Exit Route from Each Gate")
    for gate in ['G1', 'G2', 'G3']:
        cost, path, n_exp = ucs_nearest_exit(graph, gate, exits)
        print(f"  {gate}: Best Exit = {path[-1]}  |  "
              f"Cost = {cost}m  |  Path: {' → '.join(path)}")

    # --- Test 3: All exit costs from Hall H1 ---
    print("\n[TEST 3] Cost to ALL Exits from Hall H1")
    all_results = ucs_all_exits(graph, 'H1', exits)
    for exit_name in sorted(all_results.keys()):
        cost, path = all_results[exit_name]
        print(f"  → {exit_name}  |  Cost: {cost}m  |  "
              f"Path: {' → '.join(path)}")

    # --- Test 4: Cost comparison table ---
    print("\n[TEST 4] Cost Comparison: All Gates → All Exits")
    print(f"  {'':5}", end="")
    for ex in exits:
        print(f"  {ex:>10}", end="")
    print()
    for gate in ['G1', 'G2', 'G3', 'H1', 'H2', 'S1']:
        print(f"  {gate:5}", end="")
        for ex in exits:
            cost, _, _ = ucs(graph, gate, ex)
            val = f"{cost}m" if cost < float('inf') else "N/A"
            print(f"  {val:>10}", end="")
        print()

    print("\n" + "=" * 62)
    print("  UCS guarantees the MINIMUM COST path.")
    print("  Expands node with lowest cumulative g(n) first.")
    print("  Complete and optimal for non-negative edge weights.")
    print("  Time & Space: O(b^(1 + C*/ε))  where C* = optimal cost")
    print("=" * 62)
