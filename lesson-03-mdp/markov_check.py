"""Is the cell enough? Count what happens at one State, split by history."""
from collections import Counter, defaultdict

import numpy as np

from mdp import P, RIGHT, SLIDE, TERMINAL, UP, WET, push, reward, step

STEPS = 3_000_000
CELLS = list(P)


def drip_step(state, action, came_from_wet, rng):
    """Another floor: wheels stay wet for one more move after a wet cell."""
    one = push(state, action)
    two = one if one in TERMINAL else push(one, action)
    slippery = state in WET or came_from_wet
    nxt = two if slippery and rng.random() < SLIDE else one
    return nxt, reward(nxt), nxt in TERMINAL


def count(cell, action, drip, seed=0, steps=STEPS):
    """A random robot wanders from random starts. Split the slides by previous cell."""
    rng = np.random.default_rng(seed)
    table = defaultdict(Counter)
    state, before = CELLS[rng.integers(len(CELLS))], None
    normal = push(cell, action)
    for _ in range(steps):
        a = int(rng.integers(4))
        if drip:
            nxt, _, end = drip_step(state, a, before in WET, rng)
        else:
            nxt, _, end = step(state, a, rng)
        if state == cell and a == action and before is not None:
            table[before]["normal" if nxt == normal else "slide"] += 1
        state, before = nxt, state
        if end:
            state, before = CELLS[rng.integers(len(CELLS))], None
    return table


def show(title, table):
    print(title)
    for before, c in sorted(table.items()):
        n = c["normal"] + c["slide"]
        print(f"   came from {before}: {n:6} times, slide {100 * c['slide'] / n:4.1f}%")


if __name__ == "__main__":
    show("Lesson floor. State (5, 5), Action RIGHT:", count((5, 5), RIGHT, drip=False))
    show("Wheels stay wet. State (5, 6), Action UP:", count((5, 6), UP, drip=True))
