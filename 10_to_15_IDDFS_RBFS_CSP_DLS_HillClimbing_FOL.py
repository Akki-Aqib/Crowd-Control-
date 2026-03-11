# ============================================================
#  TOPIC 10: ITERATIVE DEEPENING DFS (IDDFS)
#  TOPIC 11: RECURSIVE BEST FIRST SEARCH (RBFS)
#  TOPIC 12: CONSTRAINT SATISFACTION PROBLEM (CSP)
#  TOPIC 13: DEPTH LIMITED SEARCH (DLS)
#  TOPIC 14: HILL CLIMBING
#  TOPIC 15: FIRST ORDER LOGIC (FOL)
#  Application: Crowd Control in Large Events
# ============================================================

import random
import math

random.seed(42)

# ------------------------------------------------------------------
# Shared Venue Graph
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

EXIT_CAPACITIES = {'E1': 500, 'E2': 400, 'E3': 300}
TOTAL_CROWD     = 1000


# ══════════════════════════════════════════════════════════════
#  TOPIC 10 — ITERATIVE DEEPENING DFS (IDDFS)
# ══════════════════════════════════════════════════════════════

def depth_limited_search(graph, node, goal, limit, visited=None, path=None):
    """Single pass of DLS — used by IDDFS as a subroutine."""
    if visited is None: visited = set()
    if path    is None: path    = []

    visited.add(node)
    path = path + [node]

    if node == goal:
        return path

    if limit == 0:
        return None  # Depth limit reached

    for nb in graph.get(node, []):
        if nb not in visited:
            result = depth_limited_search(graph, nb, goal, limit - 1,
                                          visited.copy(), path)
            if result:
                return result
    return None


def iddfs(graph, start, goal, max_depth=10):
    """
    Iterative Deepening DFS — repeatedly performs DLS with
    increasing depth limits until the goal is found.
    Combines: BFS completeness + DFS memory efficiency.
    """
    for depth in range(max_depth + 1):
        result = depth_limited_search(graph, start, goal, depth)
        if result:
            return result, depth
    return None, -1


def iddfs_demo():
    print("=" * 62)
    print("  TOPIC 10: ITERATIVE DEEPENING DFS (IDDFS)")
    print("=" * 62)
    test_cases = [('G1','E1'), ('G3','E3'), ('G2','E2'), ('H1','E3')]
    for src, dst in test_cases:
        path, depth_found = iddfs(graph, src, dst)
        if path:
            print(f"  {src} → {dst}  |  Found at depth: {depth_found}  "
                  f"|  Path: {' → '.join(path)}")
        else:
            print(f"  {src} → {dst}: Not found.")

    # Show level-by-level expansion
    print("\n  IDDFS exploration from G1 → E2 (depth by depth):")
    for d in range(1, 7):
        result = depth_limited_search(graph, 'G1', 'E2', d)
        status = f"FOUND: {' → '.join(result)}" if result else f"Not found at depth {d}"
        print(f"    Depth {d}: {status}")


# ══════════════════════════════════════════════════════════════
#  TOPIC 11 — RECURSIVE BEST FIRST SEARCH (RBFS)
# ══════════════════════════════════════════════════════════════

heuristic = {
    'G1': 5, 'G2': 5, 'G3': 4,
    'C1': 3, 'C2': 4, 'C3': 3,
    'H1': 2, 'H2': 2,
    'S1': 1,
    'E1': 0, 'E2': 0, 'E3': 0
}

RBFS_INF = float('inf')

def rbfs(graph, node, goal, g, f_limit, visited=None):
    """
    RBFS — Memory-efficient heuristic search.
    Keeps only the current path in memory.
    Uses f(n) = g(n) + h(n) and backtracks when a
    better alternative appears elsewhere.
    """
    if visited is None:
        visited = set()

    f = g + heuristic.get(node, 0)

    if f > f_limit:
        return None, f   # Exceeded limit — signal parent

    if node == goal:
        return [node], f

    visited.add(node)
    successors = []
    for nb in graph.get(node, []):
        if nb not in visited:
            nb_f = g + 1 + heuristic.get(nb, 0)
            successors.append((nb_f, nb))

    if not successors:
        visited.discard(node)
        return None, RBFS_INF

    successors.sort(key=lambda x: x[0])

    while True:
        best_f, best = successors[0]
        if best_f > f_limit:
            visited.discard(node)
            return None, best_f

        alt_f = successors[1][0] if len(successors) > 1 else RBFS_INF
        result, new_f = rbfs(graph, best, goal, g + 1,
                             min(f_limit, alt_f), visited)
        successors[0] = (new_f, best)
        successors.sort(key=lambda x: x[0])

        if result:
            return [node] + result, new_f


def rbfs_simplified(scores):
    """Simplified RBFS: pick corridor with best (lowest) score."""
    best = min(scores, key=scores.get)
    return best, scores[best]


def rbfs_demo():
    print("\n" + "=" * 62)
    print("  TOPIC 11: RECURSIVE BEST FIRST SEARCH (RBFS)")
    print("=" * 62)

    # Simple version
    print("\n  [Simple RBFS] Corridor heuristic scores:")
    scores = {'C1_to_E1': 2, 'C2_to_E2': 5, 'S1_to_E3': 7,
              'H1_to_E1': 3, 'H2_to_E2': 4}
    for corridor, score in sorted(scores.items(), key=lambda x: x[1]):
        bar = '▓' * score
        print(f"    {corridor:15s}  h={score}  [{bar}]")
    best, score = rbfs_simplified(scores)
    print(f"  Best corridor: {best}  (h={score})")

    # Full RBFS
    print("\n  [Full RBFS Paths]")
    for src, dst in [('G1','E1'), ('G3','E3'), ('H2','E3')]:
        result, final_f = rbfs(graph, src, dst, 0, RBFS_INF)
        if result:
            print(f"    {src} → {dst}: {' → '.join(result)}  f={final_f}")
        else:
            print(f"    {src} → {dst}: No path found.")


# ══════════════════════════════════════════════════════════════
#  TOPIC 12 — CONSTRAINT SATISFACTION PROBLEM (CSP)
# ══════════════════════════════════════════════════════════════

def resolve_routing_csp(sensor_data, camera_data, alert_data):
    """
    CSP resolves conflicts between multiple crowd routing signals.
    Rules define which exit to use given combinations of inputs.

    sensor_data : dict  {zone: recommended_exit}
    camera_data : dict  {exit: status}  ('clear' or 'blocked' or 'overloaded')
    alert_data  : dict  {zone: alert_type}  ('fire', 'panic', None)
    """
    decisions = {}

    for zone, recommended_exit in sensor_data.items():
        exit_status = camera_data.get(recommended_exit, 'clear')
        zone_alert  = alert_data.get(zone, None)

        # Constraint 1: Fire alert — use nearest safe exit
        if zone_alert == 'fire':
            for ex in exits:
                if camera_data.get(ex, 'clear') == 'clear':
                    decisions[zone] = (ex, 'FIRE ALERT — nearest safe exit')
                    break
            continue

        # Constraint 2: Panic — use least congested exit
        if zone_alert == 'panic':
            best_exit = min(exits,
                key=lambda e: 9999 if camera_data.get(e,'clear') == 'blocked' else 1)
            decisions[zone] = (best_exit, 'PANIC — redirected to least congested')
            continue

        # Constraint 3: Camera says blocked
        if exit_status == 'blocked':
            alternates = [e for e in exits if e != recommended_exit
                          and camera_data.get(e, 'clear') != 'blocked']
            if alternates:
                decisions[zone] = (alternates[0],
                    f'{recommended_exit} blocked — redirected to {alternates[0]}')
            else:
                decisions[zone] = (recommended_exit, 'All exits blocked — shelter in place')
            continue

        # Constraint 4: Overloaded — balance load
        if exit_status == 'overloaded':
            alternates = [e for e in exits if e != recommended_exit
                          and camera_data.get(e, 'clear') == 'clear']
            if alternates:
                decisions[zone] = (alternates[0],
                    f'{recommended_exit} overloaded — redirected to {alternates[0]}')
            else:
                decisions[zone] = (recommended_exit, 'Proceeding despite overload')
            continue

        # Constraint 5: No conflicts — proceed normally
        decisions[zone] = (recommended_exit, 'Normal routing — no conflicts')

    return decisions


def csp_demo():
    print("\n" + "=" * 62)
    print("  TOPIC 12: CONSTRAINT SATISFACTION PROBLEM (CSP)")
    print("=" * 62)

    sensor = {'Zone_H1': 'E1', 'Zone_H2': 'E2', 'Zone_S1': 'E3'}
    camera = {'E1': 'blocked', 'E2': 'clear', 'E3': 'overloaded'}
    alerts = {'Zone_H1': None, 'Zone_H2': 'panic', 'Zone_S1': None}

    print("\n  Input Signals:")
    print(f"    Sensor Recommendations : {sensor}")
    print(f"    Camera Status          : {camera}")
    print(f"    Zone Alerts            : {alerts}")

    print("\n  CSP Routing Decisions:")
    decisions = resolve_routing_csp(sensor, camera, alerts)
    for zone, (exit_name, reason) in decisions.items():
        print(f"    {zone:12s} → {exit_name}  |  {reason}")

    # Quick function version
    print("\n  [Quick CSP function]")
    def quick_csp(face_sensor, voice_sensor):
        if face_sensor == 'high'   and voice_sensor == 'high':   return 'E1 (both sensors: high)'
        if face_sensor == 'high'   and voice_sensor == 'normal': return 'E2 (face high only)'
        if face_sensor == 'normal' and voice_sensor == 'high':   return 'E3 (voice high only)'
        return 'Normal flow'
    for f, v in [('high','high'), ('high','normal'), ('normal','high'), ('normal','normal')]:
        print(f"    face={f:7s} voice={v:7s} → {quick_csp(f, v)}")


# ══════════════════════════════════════════════════════════════
#  TOPIC 13 — DEPTH LIMITED SEARCH (DLS)
# ══════════════════════════════════════════════════════════════

def dls(graph, node, goal, depth_limit, visited=None, path=None):
    """
    DLS restricts search to avoid exploring paths longer
    than depth_limit hops. Prevents infinite loops and
    focuses on nearby exits only.
    """
    if visited is None: visited = set()
    if path    is None: path    = []

    visited.add(node)
    path = path + [node]

    if node == goal: return path
    if depth_limit == 0: return None

    for nb in graph.get(node, []):
        if nb not in visited:
            result = dls(graph, nb, goal, depth_limit - 1,
                         visited.copy(), path)
            if result: return result
    return None


def dls_demo():
    print("\n" + "=" * 62)
    print("  TOPIC 13: DEPTH LIMITED SEARCH (DLS)")
    print("=" * 62)

    print("\n  [Effect of depth limit on path discovery: G1 → E2]")
    for limit in range(1, 8):
        result = dls(graph, 'G1', 'E2', limit)
        if result:
            print(f"    Limit={limit}: FOUND  {' → '.join(result)}")
        else:
            print(f"    Limit={limit}: Not found within depth {limit}")

    print("\n  [DLS — All gates at depth limit 4]")
    for gate in ['G1', 'G2', 'G3']:
        for ex in exits:
            result = dls(graph, gate, ex, 4)
            status = ' → '.join(result) if result else 'Not reachable within depth 4'
            print(f"    {gate} → {ex}: {status}")


# ══════════════════════════════════════════════════════════════
#  TOPIC 14 — HILL CLIMBING
# ══════════════════════════════════════════════════════════════

def congestion_cost(routes):
    """Cost function: total overload penalty across all exits."""
    penalty = 0.0
    for exit_name, load in routes.items():
        cap   = EXIT_CAPACITIES[exit_name]
        ratio = load / cap
        if ratio > 0.80:
            penalty += (ratio - 0.80) * 1000
    return penalty


def hill_climbing(initial_routes, max_steps=500):
    """
    Hill Climbing: iteratively move to a neighboring state
    if it improves (reduces) the congestion cost.
    Stops when no neighbor improves — local optimum.
    """
    current    = initial_routes.copy()
    best       = current.copy()
    steps_taken = 0

    for step in range(max_steps):
        # Generate all neighbors (shift crowds between exit pairs)
        neighbors  = []
        exit_names = list(current.keys())
        for i in range(len(exit_names)):
            for j in range(len(exit_names)):
                if i != j:
                    amount = 20
                    if current[exit_names[i]] >= amount:
                        neighbor = current.copy()
                        neighbor[exit_names[i]] -= amount
                        neighbor[exit_names[j]] += amount
                        neighbors.append(neighbor)

        # Find best neighbor
        best_neighbor = min(neighbors, key=congestion_cost)

        if congestion_cost(best_neighbor) < congestion_cost(current):
            current     = best_neighbor
            steps_taken = step + 1
            if congestion_cost(current) < congestion_cost(best):
                best = current.copy()
        else:
            break   # Local optimum reached

    return best, steps_taken, congestion_cost(best)


def hill_climbing_demo():
    print("\n" + "=" * 62)
    print("  TOPIC 14: HILL CLIMBING")
    print("=" * 62)

    scenarios = [
        {'E1': 700, 'E2': 200, 'E3': 100},
        {'E1': 500, 'E2': 400, 'E3': 100},
        {'E1': 380, 'E2': 320, 'E3': 300},
    ]

    for initial in scenarios:
        print(f"\n  Start : {initial}  Cost={congestion_cost(initial):.1f}")
        best, steps, final_cost = hill_climbing(initial)
        print(f"  Final : {best}  Cost={final_cost:.1f}  (Steps: {steps})")
        for ex, load in best.items():
            cap   = EXIT_CAPACITIES[ex]
            ratio = load / cap * 100
            status = "✓" if ratio <= 80 else "✗"
            print(f"    {ex}: {load} people ({ratio:.1f}%)  {status}")


# ══════════════════════════════════════════════════════════════
#  TOPIC 15 — FIRST ORDER LOGIC (FOL)
# ══════════════════════════════════════════════════════════════

def fol_routing_decision(density, exit_open, fire_nearby,
                          panic_level, exit_distance):
    """
    FOL rule-based routing system.
    Applies IF-THEN logical rules to determine crowd action.

    Rules (in priority order):
    R1: IF fire_nearby AND exit_open  → evacuate_immediately
    R2: IF density=critical           → emergency_all_exits
    R3: IF panic=high AND exit_open   → direct_to_exit_fast
    R4: IF density=high AND exit_open → direct_to_exit
    R5: IF density=high AND NOT open  → redirect_alternate
    R6: IF exit_distance > 200        → use_stairwell
    R7: DEFAULT                       → normal_flow
    """
    # Rule 1: Fire overrides everything
    if fire_nearby and exit_open:
        return "evacuate_immediately", "R1: Fire detected — immediate evacuation"

    # Rule 2: Critical density — trigger all exits simultaneously
    if density == 'critical':
        return "emergency_all_exits", "R2: Critical density — open all exits"

    # Rule 3: Panic + open exit
    if panic_level == 'high' and exit_open:
        return "direct_to_exit_fast", "R3: Panic detected — fast routing to exit"

    # Rule 4: High density + open exit
    if density == 'high' and exit_open:
        return "direct_to_exit", "R4: High density — direct to exit"

    # Rule 5: High density + blocked exit
    if density == 'high' and not exit_open:
        return "redirect_alternate_exit", "R5: Exit blocked — redirect"

    # Rule 6: Far exit — use stairwell shortcut
    if exit_distance > 200:
        return "use_stairwell", "R6: Distance >200m — route via stairwell"

    # Rule 7: Default — normal conditions
    return "normal_flow", "R7: Normal conditions — standard flow"


def fol_demo():
    print("\n" + "=" * 62)
    print("  TOPIC 15: FIRST ORDER LOGIC (FOL)")
    print("=" * 62)

    test_scenarios = [
        # (density,    exit_open, fire,  panic,  dist,  label)
        ('high',      True,      True,  'low',   80,  "FIRE at E1"),
        ('critical',  True,      False, 'low',   80,  "Critical density"),
        ('high',      True,      False, 'high',  80,  "High density + panic"),
        ('high',      True,      False, 'low',   80,  "Standard high density"),
        ('high',      False,     False, 'low',   80,  "Exit blocked"),
        ('normal',    True,      False, 'low',   250, "Far exit"),
        ('normal',    True,      False, 'low',   80,  "Normal conditions"),
    ]

    print(f"\n  {'Scenario':<25}  {'Decision':<28}  Rule")
    print("  " + "-" * 75)
    for density, exit_open, fire, panic, dist, label in test_scenarios:
        action, rule = fol_routing_decision(
            density, exit_open, fire, panic, dist)
        print(f"  {label:<25}  {action:<28}  {rule}")


# ══════════════════════════════════════════════════════════════
#  MAIN — Run all demos
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    iddfs_demo()
    rbfs_demo()
    csp_demo()
    dls_demo()
    hill_climbing_demo()
    fol_demo()

    print("\n" + "=" * 62)
    print("  All 6 algorithms demonstrated successfully.")
    print("  Each addresses a different aspect of crowd control.")
    print("=" * 62)
