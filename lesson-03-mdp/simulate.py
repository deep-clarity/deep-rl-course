"""Same Policy, many Episodes. Count the outcomes."""
import json
from collections import Counter

import numpy as np

from mdp import DROP, START, step
from policy import ONE_CHANGE, POLICY

EPISODES = 1000


def run_episode(policy, rng, max_steps=1000):
    """The loop from Lesson 1, without the learning line."""
    state, steps = START, []
    for _ in range(max_steps):          # A safety limit. It is not part of the MDP.
        action = policy[state]
        next_state, r, terminated = step(state, action, rng)
        steps.append((state, action, r, next_state))
        state = next_state
        if terminated:
            return steps
    raise RuntimeError("This Policy did not finish.")


def total(steps):
    """The Return of one Episode: add up its Rewards."""
    return round(sum(r for _, _, r, _ in steps), 1)


def many(policy, episodes=EPISODES, seed=0):
    rng = np.random.default_rng(seed)
    return [run_episode(policy, rng) for _ in range(episodes)]


def describe(name, runs):
    returns = [total(run) for run in runs]
    delivered = sum(run[-1][3] == DROP for run in runs)
    print(f"{name}: {delivered} delivered, {len(runs) - delivered} ended on oil, "
          f"average Return {np.mean(returns):.2f}")
    kinds = Counter((run[-1][3] == DROP, len(run), total(run)) for run in runs)
    for (ok, moves, ret), n in kinds.most_common(6):
        print(f"   {'DROP' if ok else 'OIL '} after {moves:2} moves, Return {ret:+.1f}: {n}")
    return {"delivered": delivered, "oil": len(runs) - delivered,
            "average_return": float(np.mean(returns)), "returns": returns}


if __name__ == "__main__":
    out = {"POLICY": describe("Fixed Policy", many(POLICY)),
           "ONE_CHANGE": describe("One arrow changed", many(ONE_CHANGE))}
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
