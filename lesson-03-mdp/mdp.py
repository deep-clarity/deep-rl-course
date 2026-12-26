"""The wet Warehouse, written as an MDP in plain Python dicts.

P[state][action] is a list of possible outcomes:
    (probability, next_state, reward, terminated)

A State is the robot's cell (x, y). x grows to the right, y grows downward.
"""

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]
MOVES = {UP: (0, -1), RIGHT: (1, 0), DOWN: (0, 1), LEFT: (-1, 0)}

# The same floor as Lesson 1.
COLS, ROWS = 10, 7
SHELVES = {(2, 1), (2, 2), (2, 3), (4, 3), (4, 4), (4, 5),
           (6, 1), (6, 2), (6, 3), (8, 3), (8, 4), (8, 5)}
OIL = {(5, 0), (7, 5), (3, 5)}     # The spills. Touching one ends the Episode.
START, DROP = (0, 6), (9, 0)

# New in Lesson 3: water. It never ends an Episode. It only makes wheels slide.
WET = {(1, 1), (5, 3), (7, 2), (4, 6), (5, 5)}
SLIDE = 0.2                        # Chance of sliding when LEAVING a wet cell


def free(cell):
    x, y = cell
    return 0 <= x < COLS and 0 <= y < ROWS and cell not in SHELVES


def push(cell, action):
    """One cell in the chosen direction. A wall or a shelf keeps us in place."""
    dx, dy = MOVES[action]
    target = (cell[0] + dx, cell[1] + dy)
    return target if free(target) else cell


def reward(cell):
    """The Reward depends on the cell where the robot ends up."""
    if cell == DROP:
        return 10.0
    if cell in OIL:
        return -10.0
    return -0.1


def outcomes(state, action):
    """Everything that can happen after one Action, with its probability."""
    one = push(state, action)
    ended = one == DROP or one in OIL
    two = one if ended else push(one, action)      # The slide: one cell too far
    if state not in WET or two == one:
        chances = {one: 1.0}
    else:
        chances = {one: 1 - SLIDE, two: SLIDE}
    return [(p, s, reward(s), s == DROP or s in OIL) for s, p in chances.items()]


STATES = [(x, y) for y in range(ROWS) for x in range(COLS) if free((x, y))]
TERMINAL = {DROP} | OIL

P = {s: {a: outcomes(s, a) for a in MOVES} for s in STATES if s not in TERMINAL}


def step(state, action, rng):
    """Sample one outcome from the dict. This is the whole simulator."""
    roll = rng.random()
    for p, next_state, r, terminated in P[state][action]:
        roll -= p
        if roll < 0:
            break
    return next_state, r, terminated


if __name__ == "__main__":
    print("States:", len(STATES), " non-terminal:", len(P), " terminal:", len(TERMINAL))
    print("State-Action pairs:", sum(len(row) for row in P.values()))
    print("Pairs with two outcomes:",
          sum(len(out) == 2 for row in P.values() for out in row.values()))
    for row in P.values():
        for out in row.values():
            assert abs(sum(p for p, *_ in out) - 1) < 1e-12
    print("Every list of probabilities adds up to 1.")
    print("P[(0, 6)][RIGHT] =", P[(0, 6)][RIGHT])
    print("P[(5, 5)][RIGHT] =", P[(5, 5)][RIGHT])
    print("P[(5, 5)][UP]    =", P[(5, 5)][UP])
