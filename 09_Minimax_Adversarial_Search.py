# ============================================================
#  TOPIC 9: MINIMAX ALGORITHM (ADVERSARIAL SEARCH)
#  Application: Crowd Control in Large Events
#  Problem: Safety system vs adversarial events (fire, panic,
#           blocked exits) — find routing robust to worst case
# ============================================================

# ------------------------------------------------------------------
# Problem Setup
# The Safety System (MAX player) tries to pick the routing plan
# that maximizes safety score.
# The Adversarial Event (MIN player) tries to pick the worst
# disruption (blocked exit, panic surge) to minimize safety.
# ------------------------------------------------------------------

import math

# ------------------------------------------------------------------
# Game Tree: Routing Decision Tree
# Each leaf = safety score of a final scenario
# Deeper nodes = alternate routing/disruption combinations
# ------------------------------------------------------------------

# Safety scores for terminal scenarios
# (Higher = Safer routing outcome)
SAFETY_SCORES = {
    # Safe scenarios
    'plan_E1_clear':    85,   # Route via E1, no disruption
    'plan_E1_blocked':  20,   # Route via E1, but E1 gets blocked
    'plan_E2_clear':    80,   # Route via E2, no disruption
    'plan_E2_panic':    35,   # Route via E2, panic surge at E2
    'plan_E3_clear':    78,   # Route via E3, no disruption
    'plan_E3_blocked':  15,   # Route via E3, but E3 gets blocked
    'plan_split_ok':    90,   # Split routing, all clear
    'plan_split_panic': 55,   # Split routing, partial panic
}

# Decision tree: nested dict representing game states
# Format: {state: [children]} or {state: score} for leaf nodes
game_tree = {
    'root': {
        'route_E1': {                        # MAX chooses route E1
            'no_disruption': 'plan_E1_clear',    # MIN: no disruption
            'block_E1':      'plan_E1_blocked'   # MIN: block exit
        },
        'route_E2': {                        # MAX chooses route E2
            'no_disruption': 'plan_E2_clear',
            'panic_E2':      'plan_E2_panic'
        },
        'route_E3': {                        # MAX chooses route E3
            'no_disruption': 'plan_E3_clear',
            'block_E3':      'plan_E3_blocked'
        },
        'route_split': {                     # MAX chooses split routing
            'all_clear':     'plan_split_ok',
            'partial_panic': 'plan_split_panic'
        }
    }
}


# ------------------------------------------------------------------
# Minimax Algorithm (recursive)
# ------------------------------------------------------------------
def minimax(state, is_maximizing, depth=0, alpha=-math.inf, beta=math.inf):
    """
    Recursive Minimax with Alpha-Beta Pruning.

    Args:
        state         : Current game state (dict or leaf string)
        is_maximizing : True = Safety System's turn (MAX)
                        False = Adversarial Event's turn (MIN)
        depth         : Current search depth (for display)
        alpha         : Best score MAX can guarantee so far
        beta          : Best score MIN can guarantee so far

    Returns:
        (best_score, best_action)
    """
    indent = "  " * depth

    # Base case: leaf node — return terminal safety score
    if isinstance(state, str):
        score = SAFETY_SCORES.get(state, 0)
        return score, state

    if is_maximizing:
        # Safety System maximizes the score
        best_score  = -math.inf
        best_action = None

        for action, next_state in state.items():
            score, _ = minimax(next_state, False, depth + 1, alpha, beta)

            if score > best_score:
                best_score  = score
                best_action = action

            alpha = max(alpha, best_score)
            if beta <= alpha:
                break   # Beta cut-off (pruning)

        return best_score, best_action

    else:
        # Adversarial event minimizes the score
        best_score  = math.inf
        best_action = None

        for action, next_state in state.items():
            score, _ = minimax(next_state, True, depth + 1, alpha, beta)

            if score < best_score:
                best_score  = score
                best_action = action

            beta = min(beta, best_score)
            if beta <= alpha:
                break   # Alpha cut-off (pruning)

        return best_score, best_action


# ------------------------------------------------------------------
# Evaluate all routes under adversarial conditions
# ------------------------------------------------------------------
def evaluate_all_routes(game_tree):
    """
    For each possible routing plan, find the WORST-CASE score
    (assuming the adversary plays optimally against us).
    The Safety System should pick the route with the
    highest worst-case score — the Minimax decision.
    """
    results = {}
    root_choices = game_tree['root']

    for route, disruption_subtree in root_choices.items():
        # MIN player picks worst disruption for this route
        worst_score  = math.inf
        worst_event  = None
        for event, leaf in disruption_subtree.items():
            score = SAFETY_SCORES.get(leaf, 0)
            if score < worst_score:
                worst_score = score
                worst_event = event
        results[route] = {
            'worst_case_score': worst_score,
            'worst_event':      worst_event
        }

    return results


# ------------------------------------------------------------------
# DEMO RUNS
# ------------------------------------------------------------------
if __name__ == "__main__":

    print("=" * 65)
    print("  CROWD CONTROL — MINIMAX ALGORITHM (ADVERSARIAL SEARCH)")
    print("=" * 65)

    # --- Test 1: Full Minimax from root ---
    print("\n[TEST 1] Minimax Decision (Safety System vs Adversary)")
    best_score, best_route = minimax(game_tree['root'], is_maximizing=True)
    print(f"  Optimal Routing Decision : {best_route}")
    print(f"  Guaranteed Safety Score  : {best_score}")
    print(f"  (Best outcome even under worst-case adversarial events)")

    # --- Test 2: Worst-case analysis per route ---
    print("\n[TEST 2] Worst-Case Safety Score for Each Route")
    results = evaluate_all_routes(game_tree)
    print(f"  {'Route':>15}  {'Worst-Case Score':>18}  {'Adversarial Event'}")
    for route, data in results.items():
        print(f"  {route:>15}  {data['worst_case_score']:>18}  {data['worst_event']}")

    # Pick the safest route
    safest_route = max(results, key=lambda r: results[r]['worst_case_score'])
    print(f"\n  ✓ Minimax recommends: {safest_route} "
          f"(score={results[safest_route]['worst_case_score']})")

    # --- Test 3: All terminal scenario scores ---
    print("\n[TEST 3] Terminal Scenario Safety Scores")
    for scenario, score in sorted(SAFETY_SCORES.items(), key=lambda x: -x[1]):
        bar    = '█' * (score // 5)
        status = "SAFE" if score >= 70 else ("RISKY" if score >= 40 else "DANGER")
        print(f"  {scenario:25s}  {score:3d}  {bar:<18}  {status}")

    # --- Test 4: What if route_split is chosen? ---
    print("\n[TEST 4] Minimax Sub-tree: route_split")
    split_tree = game_tree['root']['route_split']
    score, action = minimax(split_tree, is_maximizing=False)
    print(f"  Adversary's best move against split-routing: {action}")
    print(f"  Resulting safety score: {score}")

    print("\n" + "=" * 65)
    print("  Minimax finds the routing plan SAFEST under worst case.")
    print("  Safety System = MAX player  |  Adversary = MIN player")
    print("  Alpha-Beta pruning eliminates suboptimal branches.")
    print("  Time Complexity: O(b^d)  |  With pruning: O(b^(d/2))")
    print("=" * 65)
