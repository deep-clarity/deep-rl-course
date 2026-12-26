"""A fixed Policy: one arrow for every State. Nothing here learns.

We drew these arrows by hand for Lesson 3. Lesson 5 finds the best ones.
Read the map like the screen: x to the right, y downward.
# is a shelf, O is oil, D is the drop point.
"""
from mdp import COLS, DOWN, LEFT, P, RIGHT, ROWS, UP

ARROWS = """
v v > > v O > > > D
v v # > v v # > ^ ^
v v # > > v # > ^ ^
v v # v # v # ^ # ^
v v v < # > > ^ # ^
v v v O # > ^ O # ^
> > > > > ^ ^ > > ^
"""
SYMBOLS = {"^": UP, ">": RIGHT, "v": DOWN, "<": LEFT}


def read(arrows):
    rows = [line.split() for line in arrows.strip().splitlines()]
    return {(x, y): SYMBOLS[rows[y][x]]
            for y in range(ROWS) for x in range(COLS) if (x, y) in P}


POLICY = read(ARROWS)

# The same Policy with ONE arrow changed. Used at the end of the lesson.
ONE_CHANGE = {**POLICY, (5, 5): UP}
