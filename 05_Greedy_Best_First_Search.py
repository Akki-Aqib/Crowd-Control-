# ============================================================
#  TOPIC 5: GREEDY BEST FIRST SEARCH (GBFS)
#  Application: Crowd Control in Large Events
#  Problem: Route crowds using heuristic (estimated distance
#           to nearest exit) — always expand most promising node
# ============================================================

import heapq

# ------------------------------------------------------------------
# Weighted Venue Graph  {node: [(neighbor, weight), ...]}
# Weight = physical distance / corridor length (in metres)
# ------------------------------------------------------------------
graph = {
    'G1': [('C1', 20)],
    'G2': [('C2', 20)],
    'G3': [('C3', 20)],
    'C1': [('G1', 20), ('H1', 30), ('C2', 40)],
    'C2': [('G2', 20), ('C1', 40), ('H2', 50), ('C3', 30)],
    'C3': [('G3', 20), ('C2', 30), ('H2', 25)],
    'H1': [('C1', 30), ('E1', 20), ('S1', 20)],
    'H2': [('C2', 50), ('C3', 25), ('E2', 20)],
    'S1': [('H1', 20), ('H2', 30), ('E3', 10)],
    'E1': [('H1', 20)],
    'E2': [('H2', 20)],
    'E3': [('S1', 10)]
}

# ------------------------------------------------------------------
# Heuristic h(n) — estimated distance (hops) to nearest exit
# In a real system this would be Euclidean distance to exits
# ------------------------------------------------------------------
heuristic = {
    'G1': 5, 'G2': 5, 'G3': 5,
    'C1': 3, 'C2': 4, 'C3': 3,
    'H1': 2, 'H2': 2,
    'S1': 1,
    'E1': 0, 'E2': 0, 'E3': 0
}

exits = ['E1', 'E2', 'E3']


# ------------------------------------------------------------------
# Greedy Best First Search — path to specific goal
# ------------------------------------------------------------------
def greedy_bfs(graph, heuristic, start, goal):
    """
    GBFS expands the node with the LOWEST heuristic value h(n).
    Does NOT consider actual cost g(n) — purely heuristic-driven.
    Fast but not guaranteed to find the optimal path.

    Priority queue stores: (h(n), node, path)
    """
    pq      = [(heuristic[start], start, [start])]
    visited = set()

    while pq:
        h, node, path = heapq.heappop(pq)

        if node in visited:
            continue
        visited.add(node)

        if node == goal:
            return path, len(visited)

        for neighbor, weight in graph.get(node, []):
            if neighbor not in visited:
                heapq.heappush(pq, (heuristic[neighbor], neighbor, path + [neighbor]))

    return None, len(visited)


# ------------------------------------------------------------------
# GBFS to nearest exit (goal = any exit)
# ------------------------------------------------------------------
def greedy_nearest_exit(graph, heuristic, start, exits):
    """
    GBFS variant that routes to the nearest exit
    based on heuristic score only.
    """
    pq      = [(heuristic[start], start, [start])]
    visited = set()

    while pq:
        h, node, path = heapq.heappop(pq)

        if node in visited:
            continue
        visited.add(node)

        if node in exits:
            return path, len(visited)

        for neighbor, weight in graph.get(node, []):
            if neighbor not in visited:
                heapq.heappush(pq, (heuristic[neighbor], neighbor, path + [neighbor]))

    return None, len(visited)


# ------------------------------------------------------------------
# Full GBFS exploration order (for visualization)
# ------------------------------------------------------------------
def greedy_explore(graph, heuristic, start):
    """
    Shows the order in which GBFS explores venue nodes,
    always picking the node with the best heuristic score.
    """
    pq      = [(heuristic[start], start)]
    visited = set()
    order   = []

    while pq:
        h, node = heapq.heappop(pq)
        if node not in visited:
            visited.add(node)
            order.append((node, h))
            for neighbor, _ in graph.get(node, []):
                if neighbor not in visited:
                    heapq.heappush(pq, (heuristic[neighbor], neighbor))

    return order


# ------------------------------------------------------------------
# DEMO RUNS
# ------------------------------------------------------------------
if __name__ == "__main__":

    print("=" * 62)
    print("  CROWD CONTROL — GREEDY BEST FIRST SEARCH (GBFS)")
    print("=" * 62)

    # --- Test 1: GBFS paths to specific exits ---
    test_cases = [('G1', 'E2'), ('G3', 'E1'), ('G2', 'E3'), ('H2', 'E1')]
    print("\n[TEST 1] GBFS Paths to Specific Exits")
    for src, dst in test_cases:
        path, nodes_exp = greedy_bfs(graph, heuristic, src, dst)
        if path:
            print(f"  {src} → {dst}  |  Path: {' → '.join(path)}  "
                  f"|  Hops: {len(path)-1}  |  Nodes explored: {nodes_exp}")
        else:
            print(f"  {src} → {dst}: No path found.")

    # --- Test 2: Nearest exit routing ---
    print("\n[TEST 2] GBFS — Route to Nearest Exit (Heuristic-Guided)")
    for start in ['G1', 'G2', 'G3', 'H1', 'H2', 'S1']:
        path, nodes_exp = greedy_nearest_exit(graph, heuristic, start, exits)
        if path:
            print(f"  From {start}: → {path[-1]}  |  "
                  f"Path: {' → '.join(path)}  |  Nodes explored: {nodes_exp}")

    # --- Test 3: Exploration order from G1 ---
    print("\n[TEST 3] GBFS Exploration Order from G1 (h value shown)")
    explore_order = greedy_explore(graph, heuristic, 'G1')
    print("  Node exploration sequence:")
    for node, h in explore_order:
        print(f"    {node:4s}  h={h}")

    # --- Test 4: Heuristic table ---
    print("\n[TEST 4] Heuristic Values (Estimated hops to nearest exit)")
    for node, h in sorted(heuristic.items(), key=lambda x: x[1]):
        bar = '▓' * h + '░' * (5 - h)
        print(f"  {node:4s}  h={h}  [{bar}]")

    print("\n" + "=" * 62)
    print("  GBFS always expands the node with lowest h(n).")
    print("  Fast but may miss the globally optimal path.")
    print("  Suitable for real-time routing under time pressure.")
    print("  Time Complexity : O(b^m) where m = max depth")
    print("=" * 62)
