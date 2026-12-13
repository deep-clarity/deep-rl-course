# Deep Reinforcement Learning: From Zero to Robots

Code for the **Deep Clarity** course on deep reinforcement learning, in English on Deep Clarity and in Arabic on Deep Clarity بالعربي.

Every lesson has a live run: a real agent, trained by the lesson's own code. The animations in the videos are drawn from recordings of these runs, so the numbers you see on screen are the numbers this code prints.

## Lessons

| # | Lesson | Folder | Notebook |
| --- | --- | --- | --- |
| 1 | What Is Reinforcement Learning? | [`lesson-01-what-is-rl`](lesson-01-what-is-rl) | [Open in Colab](https://colab.research.google.com/github/deep-clarity/deep-rl-course/blob/main/lesson-01-what-is-rl/lesson01_what_is_rl.ipynb) |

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

A route is just the list of cells the robot stood on, like `[(0, 6), (1, 6), (2, 6), ...]`. The notebook records it while training, with a small `record()` function that only calls `reset`, `step`, `act` and `learn`. Then it hands the list to `viz.py`:

```python
import viz
viz.draw_world(env)                          # the floor
viz.draw_route(env, cells)                   # one episode
viz.draw_policy(env, agent.score)            # best move in each cell
viz.animate_routes(env, routes, titles)      # the route changing, episode by episode
viz.animate_walk(env, cells)                 # one episode, move by move
```

You can delete `viz.py` and `train.py` still runs exactly the same.

The route at episode 1, 60 and 150, and the test run (seed 0):

![Routes](lesson-01-what-is-rl/images/routes.png)

The policy the agent built from its own experience. Nobody drew these arrows:

![Policy](lesson-01-what-is-rl/images/policy.png)

The animations play inside the notebook.

## License

MIT. See [LICENSE](LICENSE).
