# ============================================================
#  TOPIC 4: DEPTH FIRST SEARCH (DFS)
#  Application: Crowd Control in Large Events
#  Problem: Explore all possible evacuation paths,
#           detect bottlenecks in deep corridor networks
# ============================================================

# ------------------------------------------------------------------
# Venue Graph
# ------------------------------------------------------------------
graph = {
    'G1': ['C1'],
    'G2': ['C2'],
    'G3': ['C3'],
    'C1': ['G1', 'H1', 'C2'],
    'C2': ['G2', 'C1', 'H2', 'C3'],
    'C3': ['G3', 'C2', 'H2'],
    'H1': ['C1', 'E1', 'S1'],
    'H2': ['C2', 'C3', 'E2', 'S1'],
    'S1': ['H1', 'H2', 'E3'],
    'E1': ['H1'],
    'E2': ['H2'],
    'E3': ['S1']
}

exits = ['E1', 'E2', 'E3']


# ------------------------------------------------------------------
# DFS: Recursive — full graph exploration
# ------------------------------------------------------------------
def dfs_recursive(graph, node, visited=None, order=None):
    """
    Recursive DFS. Explores each branch completely before
    backtracking. Records visit order.
    """
    if visited is None:
        visited = set()
    if order is None:
        order = []

    visited.add(node)
    order.append(node)

    for neighbor in graph.get(node, []):
        if neighbor not in visited:
            dfs_recursive(graph, neighbor, visited, order)

    return order


# ------------------------------------------------------------------
# DFS: Iterative — using explicit stack (avoids recursion limit)
# ------------------------------------------------------------------
def dfs_iterative(graph, start):
    """
    Iterative DFS using a stack.
    Better for very large venue graphs (avoids Python recursion limit).
    """
    stack   = [start]
    visited = set()
    order   = []

    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            order.append(node)
            # Push neighbors in reverse so left-most is processed first
            for neighbor in reversed(graph.get(node, [])):
                if neighbor not in visited:
                    stack.append(neighbor)

    return order


# ------------------------------------------------------------------
# DFS: Find ALL paths from start to goal
# ------------------------------------------------------------------
def dfs_all_paths(graph, start, goal, path=None, all_paths=None):
    """
    DFS to discover every possible route from start to goal.
    Useful for ranking multiple evacuation options.
    """
    if path     is None: path      = []
    if all_paths is None: all_paths = []

    path = path + [start]

    if start == goal:
        all_paths.append(path)
        return all_paths

    for neighbor in graph.get(start, []):
        if neighbor not in path:   # Avoid cycles
            dfs_all_paths(graph, neighbor, goal, path, all_paths)

    return all_paths


# ------------------------------------------------------------------
# DFS: Find ONE path (first found — not necessarily shortest)
# ------------------------------------------------------------------
def dfs_find_path(graph, start, goal, visited=None, path=None):
    """
    DFS returning the first path found from start to goal.
    May not be the shortest path.
    """
    if visited is None: visited = set()
    if path    is None: path    = []

    visited.add(start)
    path = path + [start]

    if start == goal:
        return path

    for neighbor in graph.get(start, []):
        if neighbor not in visited:
            result = dfs_find_path(graph, neighbor, goal, visited, path)
            if result:
                return result

    return None


# ------------------------------------------------------------------
# DFS: Detect all reachable exits from a location
# ------------------------------------------------------------------
def dfs_reachable_exits(graph, start, exits):
    """
    DFS to find every exit reachable from a given starting location.
    """
    stack    = [start]
    visited  = set()
    reachable = []

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        if node in exits:
            reachable.append(node)
        for nb in graph.get(node, []):
            if nb not in visited:
                stack.append(nb)

    return reachable


# ------------------------------------------------------------------
# DEMO RUNS
# ------------------------------------------------------------------
if __name__ == "__main__":

    print("=" * 62)
    print("  CROWD CONTROL — DEPTH FIRST SEARCH (DFS)")
    print("=" * 62)

    # --- Test 1: Recursive DFS traversal from Gate G1 ---
    print("\n[TEST 1] Recursive DFS — Full exploration from G1")
    order = dfs_recursive(graph, 'G1')
    print(f"  Visit Order : {' → '.join(order)}")

    # --- Test 2: Iterative DFS from G2 ---
    print("\n[TEST 2] Iterative DFS — Exploration from G2")
    order = dfs_iterative(graph, 'G2')
    print(f"  Visit Order : {' → '.join(order)}")

    # --- Test 3: Find ONE path G3 → E1 ---
    print("\n[TEST 3] DFS Single Path: G3 → E1")
    path = dfs_find_path(graph, 'G3', 'E1')
    if path:
        print(f"  Path Found : {' → '.join(path)}")
        print(f"  Length     : {len(path) - 1} hops")
    else:
        print("  No path found.")

    # --- Test 4: All paths from H1 to exits ---
    for ex in exits:
        print(f"\n[TEST 4] ALL DFS Paths: H1 → {ex}")
        all_paths = dfs_all_paths(graph, 'H1', ex)
        if all_paths:
            for i, p in enumerate(all_paths, 1):
                print(f"  Path {i} ({len(p)-1} hops): {' → '.join(p)}")
        else:
            print("  No path found.")

    # --- Test 5: Reachable exits from each zone ---
    print("\n[TEST 5] Reachable Exits from Each Location")
    zones = ['G1', 'G2', 'G3', 'H1', 'H2', 'S1']
    for zone in zones:
        reachable = dfs_reachable_exits(graph, zone, exits)
        print(f"  From {zone}: can reach exits {reachable}")

    print("\n" + "=" * 62)
    print("  DFS explores deep paths before backtracking.")
    print("  Good for: finding all paths, reachability analysis.")
    print("  NOT guaranteed to find the shortest path.")
    print("  Time Complexity  : O(V + E)")
    print("  Space Complexity : O(V)")
    print("=" * 62)
