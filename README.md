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

- `warehouse.py`: the world. A delivery robot on a 10 × 7 floor with shelves, spills and a drop point. It has the same `reset()` and `step()` interface as Gymnasium.
- `agents.py`: a random agent, and a learning agent (tabular Q-learning, explained in lesson 8).
- `train.py`: the agent–environment loop. It runs 1,000 random tries, then trains the learning agent for 300 episodes on ten seeds.
- `lesson01_what_is_rl.ipynb`: walks through all of it and prints every number used in the video.

## License

MIT. See [LICENSE](LICENSE).
