"""The warehouse: a delivery robot on a 10 x 7 floor.

Same interface as Gymnasium, so later lessons can switch to Gymnasium
environments without changing the training loop:
    state = env.reset()
    state, reward, terminated, truncated = env.step(action)
"""
import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = {UP: (0, -1), RIGHT: (1, 0), DOWN: (0, 1), LEFT: (-1, 0)}


class Warehouse:
    cols, rows = 10, 7
    shelves = {(2, 1), (2, 2), (2, 3), (4, 3), (4, 4), (4, 5),
               (6, 1), (6, 2), (6, 3), (8, 3), (8, 4), (8, 5)}
    spills = {(5, 0), (7, 5), (3, 5)}
    start, drop = (0, 6), (9, 0)

    DROP_REWARD = 10.0    # parcel delivered
    SPILL_REWARD = -10.0  # robot slips on a spill: episode over
    STEP_REWARD = -0.1    # every move costs a little battery
    MAX_STEPS = 200       # the shift ends

    def reset(self):
        self.pos, self.t = self.start, 0
        return self.pos

    def step(self, action):
        dx, dy = MOVES[action]
        x, y = self.pos[0] + dx, self.pos[1] + dy
        if 0 <= x < self.cols and 0 <= y < self.rows and (x, y) not in self.shelves:
            self.pos = (x, y)          # otherwise the robot bumps and stays put
        self.t += 1
        if self.pos == self.drop:
            return self.pos, self.DROP_REWARD, True, False
        if self.pos in self.spills:
            return self.pos, self.SPILL_REWARD, True, False
        return self.pos, self.STEP_REWARD, False, self.t >= self.MAX_STEPS
