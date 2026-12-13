"""Pictures of the warehouse. Drawing only.

This file never trains anything and never changes the world or the agent.
It reads them and draws them:
    draw_world(env)                 the floor, shelves, spills, start and drop
    draw_route(env, states)         one episode's path on the floor
    draw_policy(env, score)         the best move in each cell, as arrows
    show_episodes(env, routes)      several episodes side by side
    animate_routes(env, routes)     the route changing, episode by episode
    animate_walk(env, states)       one episode, move by move

A route is just the list of cells the robot stood on: [(0, 6), (1, 6), ...].
The notebook records them while it trains, then hands them to these functions.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, Circle

# Deep Clarity "Arena" colours
BG, FLOOR, EDGE = "#15171C", "#1A1D24", "#2A2F3A"
SHELF, SPILL, DROP = "#5B6476", "#FF5C8A", "#7BE07B"
ROBOT, POLICY, TEXT, MUTED = "#FF8A3D", "#38D4C4", "#ECEFF4", "#8A93A3"
ARROW = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}   # up, right, down, left (y grows downward)


def _axes(ax, env, size=4.2):
    if ax is None:
        fig, ax = plt.subplots(figsize=(size * env.cols / env.rows, size), facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_xlim(-0.5, env.cols - 0.5); ax.set_ylim(env.rows - 0.5, -0.5)   # row 0 at the top
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    return ax


def draw_world(env, ax=None, title=None):
    """The floor as the video shows it. The robot itself never sees this map."""
    ax = _axes(ax, env)
    for x in range(env.cols):
        for y in range(env.rows):
            p = (x, y)
            color = SHELF if p in env.shelves else FLOOR
            ax.add_patch(Rectangle((x - .46, y - .46), .92, .92, color=color, ec=EDGE, lw=1, zorder=1))
            if p in env.spills:
                ax.add_patch(Rectangle((x - .46, y - .46), .92, .92, color=SPILL, alpha=.35, ec=SPILL, lw=1.5, zorder=2))
                ax.text(x, y, "!", color=SPILL, ha="center", va="center", fontsize=13, fontweight="bold", zorder=3)
    dx, dy = env.drop
    ax.add_patch(Rectangle((dx - .46, dy - .46), .92, .92, fill=False, ec=DROP, lw=2.5, zorder=3))
    ax.text(dx, dy, "DROP", color=DROP, ha="center", va="center", fontsize=7, fontweight="bold", zorder=3)
    sx, sy = env.start
    ax.text(sx, sy + .33, "START", color=MUTED, ha="center", va="center", fontsize=6, zorder=3)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    return ax


def draw_route(env, states, ax=None, title=None, color=ROBOT):
    """One episode: a line through every cell the robot visited, the robot at the end."""
    ax = draw_world(env, ax, title)
    xs, ys = zip(*states)
    ax.plot(xs, ys, "-", color=color, lw=2.5, alpha=.85, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle(states[-1], .28, color=color, zorder=5))
    return ax


def draw_policy(env, score, ax=None, title="The policy: best move in each cell"):
    """For every cell the robot has visited, an arrow to the move with the highest score."""
    ax = draw_world(env, ax, title)
    for x in range(env.cols):
        for y in range(env.rows):
            p = (x, y)
            if p in env.shelves or p in env.spills or p == env.drop or not score[p].any():
                continue                                  # skip walls, ends and unvisited cells
            ux, uy = ARROW[int(np.argmax(score[p]))]
            ax.annotate("", xy=(x + .3 * ux, y + .3 * uy), xytext=(x - .3 * ux, y - .3 * uy),
                        arrowprops=dict(arrowstyle="-|>", color=POLICY, lw=2), zorder=4)
    return ax


def show_episodes(env, routes, titles, cols=2):
    """Several routes in one figure, e.g. episode 1, 60, 150 and the test run."""
    rows = int(np.ceil(len(routes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols * env.cols / env.rows, 4.4 * rows), facecolor=BG)
    for ax, states, title in zip(np.ravel(axes), routes, titles):
        draw_route(env, states, ax, title)
    for ax in np.ravel(axes)[len(routes):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def animate_routes(env, routes, titles, interval=250):
    """One frame per episode: watch the wandering route turn into the short one."""
    ax = draw_world(env)
    fig = ax.figure
    line, = ax.plot([], [], "-", color=ROBOT, lw=2.5, alpha=.85, zorder=4)
    robot = Circle(env.start, .28, color=ROBOT, zorder=5); ax.add_patch(robot)
    label = ax.set_title("", color=TEXT, fontsize=10, loc="left")

    def frame(i):
        xs, ys = zip(*routes[i])
        line.set_data(xs, ys); robot.center = routes[i][-1]; label.set_text(titles[i])
        return line, robot, label

    anim = animation.FuncAnimation(fig, frame, frames=len(routes), interval=interval, blit=False)
    plt.close(fig)                                         # show the animation, not an extra still
    return anim


def animate_walk(env, states, title="", interval=120):
    """One episode, one move per frame."""
    ax = draw_world(env, title=title)
    fig = ax.figure
    line, = ax.plot([], [], "-", color=ROBOT, lw=2.5, alpha=.85, zorder=4)
    robot = Circle(states[0], .28, color=ROBOT, zorder=5); ax.add_patch(robot)

    def frame(i):
        xs, ys = zip(*states[:i + 1])
        line.set_data(xs, ys); robot.center = states[i]
        return line, robot

    anim = animation.FuncAnimation(fig, frame, frames=len(states), interval=interval, blit=False)
    plt.close(fig)
    return anim
