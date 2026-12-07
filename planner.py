"""
planner.py - Integration (Role 5)

Main function of the project. It merges the two parts:
    wavefront.py   -> build_value_map(grid)
    trajectory.py  -> extract_trajectory(value_map, start_row, start_column)

Usage (same format as the PDF, indices start at 1 like in the PDF example):
    [value_map, trajectory] = planner(map, 13, 2)

    map         : 2D list, 0 = free, 1 = obstacle, 2 = goal
    start_row   : row of the start cell    (1-based, as printed in the PDF)
    start_column: column of the start cell (1-based, as printed in the PDF)

Returns:
    value_map  : 2D list, obstacles = 1, goal = 2, free cells = distance + 2
                 (free cells the wave cannot reach stay 0)
    trajectory : list of (row, column) tuples from the start to the goal (1-based).
                 It is an empty list if the start is on an obstacle, enclosed,
                 outside the map, or there is no path to the goal.

Big-O (R = rows, C = columns, N = R * C cells):
    Wavefront (BFS): every cell enters the queue once and checks 8 neighbours -> O(N)
    Trajectory:      at most N steps, each checks 8 neighbours                 -> O(N)
    Total time:  O(R * C)
    Total space: O(R * C)  (value_map copy + queue + trajectory)
"""

from wavefront import build_value_map
from trajectory import extract_trajectory


def planner(map, start_row, start_column):
    """Run the wavefront planner. start_row / start_column are 1-based (PDF format)."""
    # 1) value map: BFS from the goal with 8-point connectivity
    value_map = build_value_map(map)

    # 2) trajectory: the extraction code works with 0-based Python indices
    path_zero_based = extract_trajectory(value_map, start_row - 1, start_column - 1)

    # 3) convert the trajectory back to the PDF format (1-based)
    trajectory = []
    for point in path_zero_based:
        trajectory.append((point[0] + 1, point[1] + 1))

    return [value_map, trajectory]
