# Deep Reinforcement Learning: From Zero to Robots

Code for the **Deep Clarity** course on deep reinforcement learning, in English on Deep Clarity and in Arabic on Deep Clarity بالعربي.

Every lesson has a live run: a real agent running the lesson’s code. The animations in the videos are drawn from recordings of these runs, so the numbers you see on screen are the numbers this code prints.

## Lessons

| # | Lesson | Video | Folder | Notebook |
| --- | --- | --- | --- | --- |
| 1 | What Is Reinforcement Learning? | [English](https://youtu.be/J0gNXQNzBgA) · [Arabic](https://www.youtube.com/watch?v=m9TDeosMX2Y) | [`lesson-01-what-is-rl`](lesson-01-what-is-rl) | [Open in Colab](https://colab.research.google.com/github/deep-clarity/deep-rl-course/blob/main/lesson-01-what-is-rl/lesson01_what_is_rl.ipynb) |
| 2 | Explore or Exploit? The Multi-Armed Bandit | Arabic: link added after upload | [`lesson-02-explore-exploit`](lesson-02-explore-exploit) | [Open in Colab](https://colab.research.google.com/github/deep-clarity/deep-rl-course/blob/main/lesson-02-explore-exploit/lesson02_explore_exploit.ipynb) |
| 3 | Markov Decision Processes | Arabic video pending | [`lesson-03-mdp`](lesson-03-mdp) | Python scripts |

## Run it

On Google Colab: click "Open in Colab" above and choose **Runtime → Run all**.

Or paste this into one Colab cell. In Colab, shell commands need `!` and `%cd`:

```
!git clone https://github.com/deep-clarity/deep-rl-course.git
%cd deep-rl-course/lesson-01-what-is-rl
!python train.py
```

On your own computer, in a terminal (Python 3.9 or newer):

```bash
git clone https://github.com/deep-clarity/deep-rl-course.git
cd deep-rl-course
pip install -r requirements.txt
cd lesson-01-what-is-rl
python train.py
```

Lesson 1 runs in about a second on a laptop CPU.

For lesson 2, use `cd lesson-02-explore-exploit`, then `python record.py` (the teaching night, under a second) and `python train.py` (2,000 Episodes per Strategy, about a minute on a laptop CPU). Lesson 2 needs only NumPy.

## Lesson 1 files

The code is split so each file does one job. The world and the agents know nothing about drawing, and the drawing code never changes the world or the agents.

| File | Job | Changes the run? |
| --- | --- | --- |
| `warehouse.py` | The world. A delivery robot on a 10 × 7 floor with shelves, spills and a drop point. It has the same `reset()` and `step()` interface as Gymnasium. | It is the run |
| `agents.py` | A random agent, and a learning agent (tabular Q-learning, explained in lesson 8). Both have `act(state)` and `learn(...)`. | It is the run |
| `train.py` | The agent–environment loop. It runs 1,000 random tries, then trains the learning agent for 300 episodes on ten seeds. | It is the run |
| `viz.py` | Pictures only: the floor, one episode's route, the policy arrows, and two animations. | No. It only reads. |
| `lesson01_what_is_rl.ipynb` | Walks through all of it, prints every number used in the video, and draws the pictures. | |

### How the pictures work

A route is just the list of cells the robot stood on, like `[(0, 6), (1, 6), (2, 6), ...]`. A small `record()` function plays one episode and keeps that list. It only calls `reset`, `step`, `act` and `learn`, so it doesn't change how the agent learns. Then the list goes to `viz.py`.

Here is a complete example you can paste into one Colab cell. It trains the robot (seed 0, as in the video) and draws everything:

```python
!git clone -q https://github.com/deep-clarity/deep-rl-course.git
%cd deep-rl-course/lesson-01-what-is-rl

import matplotlib.pyplot as plt
from IPython.display import HTML, display
from warehouse import Warehouse
from agents import LearningAgent
import viz

def record(env, agent, learn=True):
    """Play one episode and keep every cell the robot stood on."""
    state = env.reset()
    cells, total = [state], 0.0
    while True:
        a = agent.act(state)
        n, r, term, trunc = env.step(a)
        if learn: agent.learn(state, a, r, n, term)
        cells.append(n); total += r; state = n
        if term or trunc: return cells, total

env, agent = Warehouse(), LearningAgent(Warehouse.cols, Warehouse.rows, seed=0)
routes, titles = [], []
for ep in range(300):
    agent.explore = max(0.05, 1.0 - ep / 150)
    cells, total = record(env, agent)
    routes.append(cells); titles.append(f"episode {ep + 1}: return {total:+.1f}")
agent.explore = 0.0
cells, total = record(env, agent, learn=False)       # the test run

viz.draw_world(env); plt.show()                       # the floor
viz.draw_route(env, cells); plt.show()                # one episode
viz.draw_policy(env, agent.score); plt.show()         # best move in each cell
display(HTML(viz.animate_routes(env, routes[::5], titles[::5]).to_jshtml()))   # every 5th episode
display(HTML(viz.animate_walk(env, cells).to_jshtml()))                       # the test run, move by move
```

On your own computer, drop the first two lines and run it in Jupyter from the `lesson-01-what-is-rl` folder.

You can delete `viz.py` and `train.py` still runs exactly the same.

The route at episode 1, 60 and 150, and the test run (seed 0):

![Routes](lesson-01-what-is-rl/images/routes.png)

The policy the agent built from its own experience. Nobody drew these arrows:

![Policy](lesson-01-what-is-rl/images/policy.png)

The animations play inside the notebook.

## Lesson 2 files

Five coffee machines, 1,000 orders, and a rating for the chosen cup only. Three Strategies learn the same way and differ only in how they choose. The folder's own [README](lesson-02-explore-exploit/README.md) walks through one order in the code, the UCB equation at cup 20, and a change to try.

| File | Job |
| --- | --- |
| `coffee.py` | The world. A Bandit with one State and five Actions: each machine has a hidden mean, and ratings are noisy and clipped to 0–10. |
| `agents.py` | Greedy, epsilon-greedy (epsilon = 0.1) and UCB (c = 2). All three share `learn`: `Q += (score - Q) / N`. |
| `train.py` | `run_shift` plays one Episode of 1,000 cups. `main` compares the Strategies over 2,000 independent Episodes. |
| `record.py` | Replays the teaching night from the video (seed 1) and saves every decision to `live_run.json`. |
| `lesson02_explore_exploit.ipynb` | Runs all of it and prints every number used in the video. |

Results of `python train.py` (machine 4 chosen in more than 50 of the final 100 cups):

| Strategy | Episodes | Mean Regret |
| --- | ---: | ---: |
| Greedy | 1,488 / 2,000 | 354 |
| Epsilon-greedy | 1,981 / 2,000 | 277 |
| UCB | 1,985 / 2,000 | 75 |

## Lesson 3 files

In [`lesson-03-mdp`](lesson-03-mdp), run `python mdp.py` to inspect the transition probabilities, then `python simulate.py` to compare two hand-written Policies. Changing a single arrow at (5, 5) reduces oil entries from 162 to zero in 1,000 Episodes with seed 0. Run `python record.py` to replay the routes and `python markov_check.py` to test whether position alone is enough to describe the State.

## License

MIT. See [LICENSE](LICENSE).
