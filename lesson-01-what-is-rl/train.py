"""The agent-environment loop. Runs a random agent and a learning agent,
and checks the result over several seeds."""
import json, sys
import numpy as np
from warehouse import Warehouse
from agents import RandomAgent, LearningAgent


def run_episode(env, agent, learn=True):
    state, total, steps = env.reset(), 0.0, 0
    while True:
        action = agent.act(state)
        next_state, reward, terminated, truncated = env.step(action)
        if learn:
            agent.learn(state, action, reward, next_state, terminated)
        total += reward; steps += 1; state = next_state
        if terminated or truncated:
            return total, steps, state == env.drop


def train(seed, episodes=300):
    env, agent = Warehouse(), LearningAgent(Warehouse.cols, Warehouse.rows, seed=seed)
    returns = []
    for ep in range(episodes):
        agent.explore = max(0.05, 1.0 - ep / 150)
        returns.append(run_episode(env, agent)[0])
    agent.explore = 0.0                      # test: no random moves
    test = run_episode(env, agent, learn=False)
    return returns, test


if __name__ == "__main__":
    env = Warehouse()
    rnd = [run_episode(env, RandomAgent(seed=s), learn=False) for s in range(1000)]
    print("RANDOM agent, 1000 episodes")
    print(f"  delivered {np.mean([r[2] for r in rnd]):.1%}  mean return {np.mean([r[0] for r in rnd]):.2f}"
          f"  mean steps {np.mean([r[1] for r in rnd]):.1f}")
    res = {}
    for seed in range(10):
        returns, (ret, steps, ok) = train(seed)
        res[seed] = dict(test_return=ret, test_steps=steps, delivered=bool(ok),
                         first20=float(np.mean(returns[:20])), last20=float(np.mean(returns[-20:])),
                         first_delivery=int(next((i for i, r in enumerate(returns) if r > 0), -1)) + 1)
        print(f"seed {seed}: delivered={ok} steps={steps} return={ret:.1f}  "
              f"mean return first 20 eps {res[seed]['first20']:.1f} -> last 20 eps {res[seed]['last20']:.1f}"
              f"  first delivery at episode {res[seed]['first_delivery']}")
    print("shortest possible path: computed below")
    # shortest path by BFS for reference
    from collections import deque
    q, seen = deque([(env.start, 0)]), {env.start}
    while q:
        (x, y), d = q.popleft()
        if (x, y) == env.drop: print("  BFS shortest steps:", d); break
        for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
            n = (x + dx, y + dy)
            if 0 <= n[0] < env.cols and 0 <= n[1] < env.rows and n not in env.shelves and n not in env.spills and n not in seen:
                seen.add(n); q.append((n, d + 1))
    json.dump(res, open("results.json", "w"), indent=1)
