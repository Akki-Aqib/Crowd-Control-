# ============================================================
#  TOPIC 8: A* SEARCH
#  Application: Crowd Control in Large Events
#  Problem: Optimal evacuation routing combining actual cost
#           g(n) with heuristic estimate h(n)
#  Formula: f(n) = g(n) + h(n)
# ============================================================

import heapq

# ------------------------------------------------------------------
# Weighted Venue Graph  {node: [(neighbor, cost), ...]}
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

# ------------------------------------------------------------------
# Heuristic h(n) — estimated metres remaining to nearest exit
# In a real system: h(n) = Euclidean/Manhattan distance to goal
# Must be ADMISSIBLE: h(n) <= actual remaining cost
# ------------------------------------------------------------------
heuristic_to_E1 = {
    'G1': 75, 'G2': 115, 'G3': 100,
    'C1': 55, 'C2':  90, 'C3':  70,
    'H1': 20, 'H2':  70,
    'S1': 35,
    'E1':  0, 'E2':  60, 'E3':  45
}

heuristic_to_E3 = {
    'G1': 80, 'G2': 105, 'G3': 65,
    'C1': 60, 'C2':  85, 'C3': 60,
    'H1': 25, 'H2':  65,
    'S1': 10,
    'E1': 45, 'E2':  50, 'E3':  0
}

# Generic: estimated distance to nearest exit
heuristic_nearest = {
    'G1': 75, 'G2': 65, 'G3': 60,
    'C1': 55, 'C2': 55, 'C3': 45,
    'H1': 20, 'H2': 20,
    'S1': 10,
    'E1':  0, 'E2':  0, 'E3':  0
}

exits = ['E1', 'E2', 'E3']


# ------------------------------------------------------------------
# A* Search — path to specific goal
# ------------------------------------------------------------------
def astar(graph, heuristic, start, goal):
    """
    A* Search uses f(n) = g(n) + h(n) as the priority.
    - g(n) = actual cost from start to n
    - h(n) = estimated cost from n to goal (heuristic)

    With an admissible heuristic, A* is both complete and optimal.
    Priority queue: (f_score, g_score, node, path)
    """
    start_h = heuristic.get(start, 0)
    pq      = [(start_h, 0, start, [start])]
    visited = {}   # node → best known g(n)

    while pq:
        f, g, node, path = heapq.heappop(pq)

        if node in visited and visited[node] <= g:
            continue
        visited[node] = g

        if node == goal:
            return g, path, len(visited)

        for neighbor, weight in graph.get(node, []):
            new_g = g + weight
            if visited.get(neighbor, float('inf')) > new_g:
                new_h = heuristic.get(neighbor, 0)
                new_f = new_g + new_h
                heapq.heappush(pq, (new_f, new_g, neighbor, path + [neighbor]))

    return float('inf'), None, len(visited)


# ------------------------------------------------------------------
# A* to nearest exit
# ------------------------------------------------------------------
def astar_nearest_exit(graph, heuristic, start, exits):
    """
    A* routing to the nearest exit considering both
    actual distance and heuristic estimate.
    """
    pq      = [(heuristic.get(start, 0), 0, start, [start])]
    visited = {}

    while pq:
        f, g, node, path = heapq.heappop(pq)

        if node in visited and visited[node] <= g:
            continue
        visited[node] = g

        if node in exits:
            return g, path, len(visited)

        for neighbor, weight in graph.get(node, []):
            new_g = g + weight
            if visited.get(neighbor, float('inf')) > new_g:
                new_h = heuristic.get(neighbor, 0)
                heapq.heappush(pq, (new_g + new_h, new_g, neighbor, path + [neighbor]))

    return float('inf'), None, len(visited)


# ------------------------------------------------------------------
# Compare A* vs UCS (shows benefit of heuristic)
# ------------------------------------------------------------------
def ucs_plain(graph, start, goal):
    """Plain UCS for comparison (no heuristic)."""
    pq      = [(0, start, [start])]
    visited = {}
    while pq:
        cost, node, path = heapq.heappop(pq)
        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost
        if node == goal:
            return cost, path, len(visited)
        for nb, w in graph.get(node, []):
            nc = cost + w
            if visited.get(nb, float('inf')) > nc:
                heapq.heappush(pq, (nc, nb, path + [nb]))
    return float('inf'), None, len(visited)


# ------------------------------------------------------------------
# DEMO RUNS
# ------------------------------------------------------------------
if __name__ == "__main__":

    print("=" * 65)
    print("  CROWD CONTROL — A* SEARCH")
    print("  f(n) = g(n) + h(n)")
    print("=" * 65)

    # --- Test 1: A* paths to E1 ---
    print("\n[TEST 1] A* Paths → Exit E1 (with heuristic_to_E1)")
    for src in ['G1', 'G2', 'G3', 'H2', 'S1']:
        cost, path, n = astar(graph, heuristic_to_E1, src, 'E1')
        print(f"  {src} → E1  |  Cost: {cost}m  "
              f"|  Path: {' → '.join(path) if path else 'None'}  "
              f"|  Nodes: {n}")

    # --- Test 2: A* to nearest exit ---
    print("\n[TEST 2] A* — Route to Nearest Exit")
    for start in ['G1', 'G2', 'G3', 'H1', 'H2', 'S1']:
        cost, path, n = astar_nearest_exit(graph, heuristic_nearest, start, exits)
        if path:
            print(f"  {start}: → {path[-1]}  |  Cost: {cost}m  "
                  f"|  Path: {' → '.join(path)}  |  Nodes: {n}")

    # --- Test 3: A* vs UCS — efficiency comparison ---
    print("\n[TEST 3] A* vs UCS — Nodes Explored Comparison")
    print(f"  {'Route':12}  {'A* cost':>9}  {'A* nodes':>9}  "
          f"{'UCS cost':>10}  {'UCS nodes':>10}  {'Savings':>8}")
    for src, dst in [('G1','E1'),('G1','E2'),('G1','E3'),
                     ('G3','E1'),('G2','E3')]:
        a_cost, _, a_n = astar(graph, heuristic_to_E1, src, dst)
        u_cost, _, u_n = ucs_plain(graph, src, dst)
        saving = f"{round((1 - a_n/u_n)*100)}%" if u_n else "N/A"
        route = f"{src}→{dst}"
        print(f"  {route:12}  {a_cost:>9}  {a_n:>9}  "
              f"{u_cost:>10}  {u_n:>10}  {saving:>8}")

    # --- Test 4: f, g, h values step-by-step ---
    print("\n[TEST 4] A* Step-by-Step: G1 → E3")
    print("  Node expansion with f=g+h values:")
    path_nodes = ['G1', 'C1', 'H1', 'S1', 'E3']
    g = 0
    for i, node in enumerate(path_nodes):
        h   = heuristic_to_E3.get(node, 0)
        f   = g + h
        edge_cost = 0
        if i > 0:
            prev = path_nodes[i-1]
            for nb, w in graph.get(prev, []):
                if nb == node:
                    edge_cost = w
                    break
            g += edge_cost
            f = g + h
        print(f"  {node:4s}  g={g:3d}m  h={h:3d}m  f={f:3d}m")

    print("\n" + "=" * 65)
    print("  A* is OPTIMAL with admissible heuristic h(n) <= h*(n).")
    print("  More efficient than UCS — heuristic prunes search space.")
    print("  Best algorithm when good heuristic is available.")
    print("=" * 65)
