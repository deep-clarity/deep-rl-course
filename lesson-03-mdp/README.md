# Lesson 3 · Markov Decision Processes, Visually

Two deliveries use the same robot and the same arrows. One arrives. One ends in the oil. Can you find the exact move where they split, before you run anything?

You need Python 3.9 or newer, and NumPy (`python -m pip install numpy`).

## Run it

```bash
python mdp.py            # the MDP: States, Actions, probabilities
python record.py         # the first Episodes from the video, and live_run.json
python simulate.py       # 1,000 Episodes, then the same with one arrow changed
python markov_check.py   # is the cell enough as a State? (a few seconds)
```

## Read it in this order

1. **`mdp.py`** builds `P`. Look up any cell: `P[state][action]` is a list of `(probability, next_state, reward, terminated)`.
2. **`policy.py`** is one arrow for every State. We drew it by hand. Nothing learns in this lesson.
3. **`simulate.py`** plays Episodes. The Policy never changes. Only the slides do.
4. **`markov_check.py`** tests the Markov property by counting.

## Oil and water

Oil ends the Episode with a Reward of -10. Water never ends anything. When the robot leaves a wet cell, it moves one cell with probability 0.8, or slides two cells with probability 0.2. A wall or a shelf stops the slide. A slide counts as one move.

## The results

| Result of the fixed Policy | Return | Probability by hand | In 1,000 Episodes (seed 0) |
| --- | ---: | ---: | ---: |
| Delivered in 15 moves | +8.6 | 0.512 | 523 |
| Delivered in 14 moves | +8.7 | 0.288 | 271 |
| Delivered in 13 moves | +8.8 | 0.040 | 44 |
| Oil after 7 moves | -10.6 | 0.160 | 162 |

The average Return is 5.53 in these 1,000 Episodes. Multiplying and adding the table gives 5.5648. With one arrow changed, at (5, 5), no Episode ends in the oil and the average is 8.62.

## Try it

1. Work out 0.512 by hand. Which three wet cells does the robot cross, and what must happen at each?
2. In `P[(5, 5)][RIGHT]`, multiply each Reward by its probability and add them. Do the same for `UP`. What does the difference tell you?
3. Set `SLIDE = 0.5` in `mdp.py`. Predict the share of Episodes that end in the oil, then run `simulate.py`.
