"""
plotting.py -- Visualisation utilities for the wavefront planner.

Functions
---------
find_goal(grid_map)
    Locate the goal cell (value 2) in a map.
plot_trajectory(grid_map, trajectory, start_row, start_col, ...)
    Draw the map with obstacles, the planned trajectory, the start and the goal.
plot_value_map(grid_map, value_map, trajectory, ...)
    Draw the wavefront values as a colour map, optionally with the trajectory.
load_maze(path)
    Read maze.mat and return the map as a list of lists of ints.
run_small_example()
    Produce the figures for planner(map, 13, 2) on the 20x14 example map.
run_big_maze(path)
    Produce the figures for planner(map, 45, 4) on maze.mat.

Index convention
----------------
Start positions and trajectories use 1-based (row, column) indices, as in the
reference example planner(map, 13, 2), whose trajectory ends at (3, 18).
Every plotting function takes `one_indexed=True` by default; pass
`one_indexed=False` for 0-based coordinates.

Map encoding: 1 = obstacle, 0 = free space, 2 = goal.
Drawing is done with matplotlib; the planning logic is in planner.py.
"""

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# --------------------------------------------------------------------------
# Cell codes used only for drawing
# --------------------------------------------------------------------------
CODE_FREE = 0
CODE_OBSTACLE = 1
CODE_PATH = 2
CODE_START = 3
CODE_GOAL = 4

# Colour scheme for the trajectory figure
COLOR_FREE = "#FFFFFF"       # white
COLOR_OBSTACLE = "#00008B"   # dark blue
COLOR_PATH = "#8B0000"       # dark red
COLOR_START = "#1E90FF"      # bright blue
COLOR_GOAL = "#90EE90"       # light green


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def find_goal(grid_map):
    """Return (row, col) (0-indexed) of the first cell equal to 2, or None."""
    for r in range(len(grid_map)):
        for c in range(len(grid_map[r])):
            if grid_map[r][c] == 2:
                return (r, c)
    return None


def _build_display_grid(grid_map, trajectory, start_row, start_col, one_indexed):
    """Convert the map + trajectory into a grid of drawing codes (0-indexed)."""
    offset = 1 if one_indexed else 0
    n_rows = len(grid_map)
    n_cols = len(grid_map[0])

    display = []
    for r in range(n_rows):
        row = []
        for c in range(n_cols):
            if grid_map[r][c] == 1:
                row.append(CODE_OBSTACLE)
            else:
                row.append(CODE_FREE)
        display.append(row)

    # Path cells
    for point in trajectory:
        r = point[0] - offset
        c = point[1] - offset
        if 0 <= r < n_rows and 0 <= c < n_cols:
            display[r][c] = CODE_PATH

    # Goal (from the map itself, so it works for any goal position)
    goal = find_goal(grid_map)
    if goal is not None:
        display[goal[0]][goal[1]] = CODE_GOAL

    # Start drawn last so it is never hidden by the path
    sr = start_row - offset
    sc = start_col - offset
    if 0 <= sr < n_rows and 0 <= sc < n_cols:
        display[sr][sc] = CODE_START

    return display


def _figure_size(n_rows, n_cols, max_side=9.0):
    """Pick a figure size that keeps square cells and fits on a report page."""
    if n_cols >= n_rows:
        width = max_side
        height = max_side * n_rows / n_cols
    else:
        height = max_side
        width = max_side * n_cols / n_rows
    # leave some room for title / legend
    return (max(width, 4.0), max(height, 3.0) + 0.6)


# --------------------------------------------------------------------------
# Main plotting functions
# --------------------------------------------------------------------------
def plot_trajectory(grid_map, trajectory, start_row, start_col,
                    title="Trajectory Map", save_path=None, show=True,
                    one_indexed=True, show_legend=True):
    """
    Draw the map and the trajectory found by the planner.

    Parameters
    ----------
    grid_map    : list of lists, 1 = obstacle, 0 = free, 2 = goal
    trajectory  : list of (row, col) pairs returned by planner()
    start_row, start_col : start cell, same indexing as `trajectory`
    title       : figure title
    save_path   : if given, the figure is saved there (PNG, PDF, ...)
    show        : call plt.show() at the end
    one_indexed : True if trajectory/start use 1-based indices (reference example)
    show_legend : draw a small colour legend under the map
    """
    if len(trajectory) == 0:
        title = title + " (no path found)"
    display = _build_display_grid(grid_map, trajectory, start_row, start_col, one_indexed)
    n_rows = len(display)
    n_cols = len(display[0])

    cmap = ListedColormap([COLOR_FREE, COLOR_OBSTACLE, COLOR_PATH, COLOR_START, COLOR_GOAL])

    fig, ax = plt.subplots(figsize=_figure_size(n_rows, n_cols))
    # vmin/vmax fixed so every code always maps to the same colour
    ax.imshow(display, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")

    # On big maps a single cell is ~1 pixel, so add visible markers for start/goal
    if max(n_rows, n_cols) > 60:
        offset = 1 if one_indexed else 0
        goal = find_goal(grid_map)
        ax.scatter([start_col - offset], [start_row - offset], s=80, c=COLOR_START,
                   edgecolors="black", linewidths=1, zorder=5)
        if goal is not None:
            ax.scatter([goal[1]], [goal[0]], s=80, c=COLOR_GOAL,
                       edgecolors="black", linewidths=1, zorder=5)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    if show_legend:
        handles = [
            Patch(facecolor=COLOR_OBSTACLE, edgecolor="black", label="Obstacle"),
            Patch(facecolor=COLOR_PATH, edgecolor="black", label="Trajectory"),
            Patch(facecolor=COLOR_START, edgecolor="black", label="Start"),
            Patch(facecolor=COLOR_GOAL, edgecolor="black", label="Goal"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  ncol=4, frameon=False, fontsize=9)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_value_map(grid_map, value_map, trajectory=None, title="Wavefront Value Map",
                   save_path=None, show=True, one_indexed=True, annotate=None):
    """
    Optional extra figure: colour the wavefront values (cost-to-goal).
    Obstacles are drawn dark blue, free cells are coloured by value.
    If `annotate` is None, numbers are written in the cells only for small maps.
    """
    n_rows = len(value_map)
    n_cols = len(value_map[0])
    if annotate is None:
        annotate = (n_rows * n_cols) <= 600

    # Largest value among free cells, to scale the colours
    max_val = 2
    for r in range(n_rows):
        for c in range(n_cols):
            if grid_map[r][c] != 1 and value_map[r][c] > max_val:
                max_val = value_map[r][c]

    # Obstacles and unreachable free cells (value 0) -> NaN, painted by a background layer
    shown = []
    background = []
    for r in range(n_rows):
        row = []
        bg_row = []
        for c in range(n_cols):
            if grid_map[r][c] == 1:
                row.append(float("nan"))
                bg_row.append(0)          # obstacle
            elif value_map[r][c] < 2:
                row.append(float("nan"))
                bg_row.append(1)          # free but unreachable
            else:
                row.append(value_map[r][c])
                bg_row.append(2)          # reachable (covered by values)
        shown.append(row)
        background.append(bg_row)

    cmap = matplotlib.colormaps["viridis_r"].copy()
    cmap.set_bad((0, 0, 0, 0))            # transparent where there is no value

    fig, ax = plt.subplots(figsize=_figure_size(n_rows, n_cols))
    ax.imshow(background, cmap=ListedColormap([COLOR_OBSTACLE, "#BBBBBB", COLOR_FREE]),
              vmin=0, vmax=2, interpolation="nearest")
    img = ax.imshow(shown, cmap=cmap, vmin=2, vmax=max_val, interpolation="nearest")
    fig.colorbar(img, ax=ax, fraction=0.04, pad=0.02, label="Distance value")

    if annotate:
        for r in range(n_rows):
            for c in range(n_cols):
                if grid_map[r][c] != 1 and value_map[r][c] >= 2:
                    # dark text on light (low-value) cells, white text on dark cells
                    if value_map[r][c] < 2 + (max_val - 2) * 0.45:
                        text_color = "black"
                    else:
                        text_color = "white"
                    ax.text(c, r, str(value_map[r][c]), ha="center", va="center",
                            fontsize=6, color=text_color)

    if trajectory:
        offset = 1 if one_indexed else 0
        xs = []
        ys = []
        for point in trajectory:
            ys.append(point[0] - offset)
            xs.append(point[1] - offset)
        ax.plot(xs, ys, color=COLOR_PATH, linewidth=2)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# --------------------------------------------------------------------------
# Loading maze.mat
# --------------------------------------------------------------------------
def load_maze(path="maze.mat"):
    """
    Load the big maze from a MATLAB .mat file and return it as a list of lists
    of Python ints.  The variable inside the file is found automatically
    (first 2-D array that is not a MATLAB header entry), so it works whether it
    is called `map`, `maze`, etc.
    """
    from scipy.io import loadmat   # file I/O only; not used by the algorithm

    data = loadmat(path)
    for key in data:
        if key.startswith("__"):
            continue
        value = data[key]
        if getattr(value, "ndim", 0) == 2:
            grid = []
            for r in range(value.shape[0]):
                row = []
                for c in range(value.shape[1]):
                    row.append(int(value[r][c]))
                grid.append(row)
            return grid
    raise ValueError("No 2-D array found in " + path)


# --------------------------------------------------------------------------
# Ready-made runs for the example map and the big maze
# --------------------------------------------------------------------------
SMALL_MAP = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 2, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
]


def run_small_example(save_path="small_map_trajectory.png", show=True):
    """Run planner(map, 13, 2) on the 20x14 example map and save the figures."""
    from planner import planner

    value_map, trajectory = planner(SMALL_MAP, 13, 2)
    plot_trajectory(SMALL_MAP, trajectory, 13, 2,
                    title="Trajectory Map", save_path=save_path, show=show)
    plot_value_map(SMALL_MAP, value_map, trajectory,
                   title="Wavefront Value Map (small map)",
                   save_path="small_map_values.png", show=show)
    return value_map, trajectory


def run_big_maze(path="maze.mat", save_path="big_maze_trajectory.png", show=True):
    """Run planner(map, 45, 4) on maze.mat and save the figures."""
    from planner import planner

    grid_map = load_maze(path)
    value_map, trajectory = planner(grid_map, 45, 4)
    plot_trajectory(grid_map, trajectory, 45, 4,
                    title="Trajectory Map", save_path=save_path, show=show,
                    show_legend=True)
    plot_value_map(grid_map, value_map, trajectory,
                   title="Wavefront Value Map (big maze)",
                   save_path="big_maze_values.png", show=show, annotate=False)
    return grid_map, value_map, trajectory


if __name__ == "__main__":
    run_small_example()
    run_big_maze("maze.mat")