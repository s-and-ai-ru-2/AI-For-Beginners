import json


def simulate(actions):
    """Trace at most five actions, stopping on entry into state 2."""
    moves = {"left": -1, "right": 1}
    state = 0
    steps = []
    stop = "actions_exhausted"

    for action in actions:
        if action not in moves:
            raise ValueError(f"unknown action: {action}")
        next_state = max(0, min(2, state + moves[action]))
        steps.append({
            "from": state,
            "action": action,
            "to": next_state,
            "reward": int(next_state == 2),
        })
        state = next_state
        if state == 2:
            stop = "terminal"
            break
        if len(steps) == 5:
            stop = "step_cap"
            break

    return {
        "steps": steps,
        "final_state": state,
        "total_reward": sum(step["reward"] for step in steps),
        "stop": stop,
    }


if __name__ == "__main__":
    print(json.dumps(simulate(["right", "right"])))
