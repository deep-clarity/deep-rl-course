"""Two agents with the same two methods: act(state) and learn(...)."""
import numpy as np


class RandomAgent:
    """Picks any of the four moves. Never learns."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, state):
        return int(self.rng.integers(4))

    def learn(self, state, action, reward, next_state, done):
        pass


class LearningAgent:
    """Keeps a score for every move in every cell, and nudges it toward what happened.
    (This is tabular Q-learning. Lesson 8 opens the box; here it is only a learner.)"""
    def __init__(self, cols, rows, seed=0, step_size=0.5, discount=0.95):
        self.score = np.zeros((cols, rows, 4))
        self.rng = np.random.default_rng(seed)
        self.step_size, self.discount = step_size, discount
        self.explore = 1.0               # chance of trying a random move

    def act(self, state):
        if self.rng.random() < self.explore:
            return int(self.rng.integers(4))
        s = self.score[state]
        return int(self.rng.choice(np.flatnonzero(s == s.max())))

    def learn(self, state, action, reward, next_state, done):
        future = 0.0 if done else self.discount * self.score[next_state].max()
        target = reward + future
        self.score[state][action] += self.step_size * (target - self.score[state][action])
