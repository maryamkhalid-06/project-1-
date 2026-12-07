"""
tests.py - Testing & Validation (Role 4)

Checks the wavefront planner against the PDF example and a set of edge cases.

How to run (from the folder that contains wavefront.py / trajectory.py / planner.py):
    python tests.py

Files under test:
    wavefront.py   -> build_value_map(grid)
    trajectory.py  -> extract_trajectory(value_map, start_row, start_col)
    planner.py     -> planner(map, start_row, start_col) -> [value_map, trajectory]

The wavefront and trajectory parts are tested on their own first, so if the
final planner fails we can tell WHICH part is responsible.

INDEXING NOTE
    The PDF prints the example as planner(map, 13, 2) with the trajectory
    starting at "13 2" and ending at "3 18": that is 1-based (MATLAB style).
    wavefront.py / trajectory.py work on 0-based Python indices.
    PLANNER_ONE_BASED tells the planner tests which convention planner.py uses:
        True  -> planner(map, 13, 2) and the returned trajectory is 1-based (PDF format)
        False -> planner(map, 12, 1) and the returned trajectory is 0-based
    Set it to match whatever the integration part (planner.py) does.

Error convention used by the tests (taken from trajectory.py):
    start on an obstacle / enclosed / unreachable / out of the map -> trajectory == []
"""

import os
import sys

PLANNER_ONE_BASED = True      # <-- change to False if planner.py is 0-based

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wavefront import build_value_map
from trajectory import extract_trajectory

try:
    from planner import planner
    HAVE_PLANNER = True
except ImportError:
    planner = None
    HAVE_PLANNER = False


# ----------------------------------------------------------------------------
# Test data from the PDF (the 14 x 20 example map)
# ----------------------------------------------------------------------------

# value_map printed in the PDF for planner(map, 13, 2)
PDF_VALUE_MAP = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 21, 20, 19, 18, 18, 1, 1, 14, 14, 14, 14, 14, 14, 1, 1, 3, 3, 3, 1],
    [1, 21, 20, 19, 18, 17, 1, 1, 14, 13, 13, 13, 13, 13, 1, 1, 3, 2, 3, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 12, 12, 12, 1, 1, 3, 3, 3, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 11, 11, 1, 1, 4, 4, 4, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 10, 1, 1, 5, 5, 5, 1],
    [1, 21, 20, 19, 1, 1, 1, 1, 1, 13, 12, 11, 10, 9, 1, 1, 6, 6, 6, 1],
    [1, 21, 20, 19, 1, 1, 1, 1, 1, 13, 12, 11, 10, 9, 8, 7, 7, 7, 7, 1],
    [1, 21, 20, 19, 18, 17, 17, 1, 1, 13, 12, 11, 10, 9, 8, 8, 8, 8, 8, 1],
    [1, 21, 20, 19, 18, 17, 16, 1, 1, 13, 12, 11, 10, 9, 9, 9, 9, 9, 9, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 10, 1, 10, 10, 10, 10, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 11, 1, 1, 11, 11, 11, 11, 1],
    [1, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 12, 1, 1, 1, 12, 12, 12, 12, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
]

# trajectory printed in the PDF (1-based: row, column)
PDF_TRAJECTORY_1BASED = [
    (13, 2), (13, 3), (13, 4), (13, 5), (13, 6), (13, 7), (13, 8), (13, 9),
    (13, 10), (13, 11), (12, 12), (11, 13), (10, 14), (9, 15), (8, 16),
    (7, 17), (6, 17), (5, 17), (4, 17), (3, 18),
]
PDF_START_1BASED = (13, 2)
PDF_GOAL_1BASED = (3, 18)


def to_zero_based(path):
    return [(r - 1, c - 1) for (r, c) in path]


def pdf_map():
    """The original map (0 free, 1 obstacle, 2 goal) rebuilt from the PDF value_map."""
    grid = []
    for row in PDF_VALUE_MAP:
        new_row = []
        for v in row:
            if v == 1 or v == 2:
                new_row.append(v)
            else:
                new_row.append(0)
        grid.append(new_row)
    return grid


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

class Skip(Exception):
    pass


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_equal(actual, expected, what):
    if actual != expected:
        raise AssertionError("%s\n   expected: %s\n   got:      %s" % (what, expected, actual))


def copy_grid(grid):
    return [[v for v in row] for row in grid]


def first_difference(a, b):
    """Return (row, col, a_value, b_value) of the first differing cell, or None."""
    if len(a) != len(b):
        return ("rows", len(a), len(b))
    for r in range(len(a)):
        if len(a[r]) != len(b[r]):
            return ("cols in row %d" % r, len(a[r]), len(b[r]))
        for c in range(len(a[r])):
            if a[r][c] != b[r][c]:
                return (r, c, a[r][c], b[r][c])
    return None


def check_valid_path(value_map, path, start, what="path"):
    """A valid optimal path: starts at start, ends at the goal (2), every step is a
    legal 8-neighbour move onto a free cell and the value drops by exactly 1."""
    check(len(path) > 0, what + ": trajectory is empty")
    check_equal(path[0], start, what + ": wrong first cell")
    check(value_map[path[-1][0]][path[-1][1]] == 2, what + ": last cell is not the goal")
    check_equal(len(path), value_map[start[0]][start[1]] - 2 + 1,
                what + ": length is not optimal (should be start value - 1)")
    for i in range(1, len(path)):
        r0, c0 = path[i - 1]
        r1, c1 = path[i]
        dr = r1 - r0
        dc = c1 - c0
        check(dr >= -1 and dr <= 1 and dc >= -1 and dc <= 1 and (dr != 0 or dc != 0),
              what + ": step %d is not an 8-neighbour move: %s -> %s" % (i, path[i - 1], path[i]))
        check(value_map[r1][c1] >= 2, what + ": step %d goes onto an obstacle/unreached cell %s" % (i, path[i]))
        check(value_map[r1][c1] == value_map[r0][c0] - 1,
              what + ": step %d value does not drop by 1 (%d -> %d)" % (i, value_map[r0][c0], value_map[r1][c1]))


def planner_call(grid, row0, col0):
    """Call planner with 0-based indices; return (value_map, trajectory) with a 0-based trajectory."""
    if not HAVE_PLANNER:
        raise Skip("planner.py not found yet (Role 5)")
    if PLANNER_ONE_BASED:
        result = planner(grid, row0 + 1, col0 + 1)
    else:
        result = planner(grid, row0, col0)
    value_map = result[0]
    trajectory = [tuple(p) for p in result[1]]
    if PLANNER_ONE_BASED:
        trajectory = to_zero_based(trajectory)
    return value_map, trajectory


# ----------------------------------------------------------------------------
# PART A - wavefront.py on its own
# ----------------------------------------------------------------------------

def test_wavefront_matches_pdf_value_map():
    vm = build_value_map(pdf_map())
    diff = first_difference(vm, PDF_VALUE_MAP)
    check(diff is None, "value_map differs from the PDF at (row, col, got, expected) = %s" % (diff,))


def test_wavefront_does_not_modify_input():
    grid = pdf_map()
    before = copy_grid(grid)
    build_value_map(grid)
    check_equal(grid, before, "build_value_map changed the input map")


def test_wavefront_obstacles_and_goal_unchanged():
    grid = pdf_map()
    vm = build_value_map(grid)
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c] == 1:
                check(vm[r][c] == 1, "obstacle at (%d,%d) changed to %s" % (r, c, vm[r][c]))
            if grid[r][c] == 2:
                check(vm[r][c] == 2, "goal at (%d,%d) changed to %s" % (r, c, vm[r][c]))


def test_wavefront_uses_8_connectivity():
    # 3x3 free map, goal in a corner: the opposite corner must be 4 (2 diagonal steps).
    grid = [[2, 0, 0], [0, 0, 0], [0, 0, 0]]
    vm = build_value_map(grid)
    check_equal(vm, [[2, 3, 4], [3, 3, 4], [4, 4, 4]], "wrong 8-connectivity values")


def test_wavefront_unreachable_cells_stay_zero():
    # free cell (1,1) is walled in; the rest is reachable
    grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 1, 1, 1, 0],
        [2, 0, 0, 0, 0],
    ]
    vm = build_value_map(grid)
    check(vm[2][2] == 0, "walled-in cell should stay 0, got %s" % vm[2][2])
    check(vm[0][0] != 0, "reachable cell stayed 0")


def test_wavefront_wall_splits_map():
    # a full wall column: the goal's side is filled, the other side stays 0
    grid = [
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [2, 0, 1, 0, 0],
    ]
    vm = build_value_map(grid)
    for r in range(3):
        check(vm[r][3] == 0 and vm[r][4] == 0, "cell behind the wall should stay 0")
        check(vm[r][0] >= 2 and vm[r][1] >= 2, "cell on the goal side should be reached")


def test_wavefront_different_goal_positions():
    base = [[0, 0, 0, 0, 0, 0] for _ in range(4)]
    for (gr, gc) in [(0, 0), (0, 5), (3, 0), (3, 5), (1, 3), (2, 2)]:
        grid = copy_grid(base)
        grid[gr][gc] = 2
        vm = build_value_map(grid)
        for r in range(4):
            for c in range(6):
                dr = r - gr if r > gr else gr - r
                dc = c - gc if c > gc else gc - c
                cheb = dr if dr > dc else dc
                check(vm[r][c] == cheb + 2,
                      "goal (%d,%d): cell (%d,%d) = %s, expected %d" % (gr, gc, r, c, vm[r][c], cheb + 2))


def test_wavefront_no_goal_does_not_crash():
    grid = [[0, 0], [0, 1]]
    vm = build_value_map(grid)
    check_equal(vm, [[0, 0], [0, 1]], "map without a goal should be returned unchanged")


# ----------------------------------------------------------------------------
# PART B - trajectory.py on its own (uses the PDF value_map, so it does not
#          depend on wavefront.py)
# ----------------------------------------------------------------------------

def test_trajectory_matches_pdf_example():
    start = (PDF_START_1BASED[0] - 1, PDF_START_1BASED[1] - 1)
    path = extract_trajectory(PDF_VALUE_MAP, start[0], start[1])
    check_equal(path, to_zero_based(PDF_TRAJECTORY_1BASED), "trajectory differs from the PDF example (0-based shown)")


def test_trajectory_priority_straight_before_diagonal():
    # from (1,2) both left (1,1) and up-left (0,1) have value 3 -> must pick left
    vm = build_value_map([[2, 0, 0], [0, 0, 0], [0, 0, 0]])
    path = extract_trajectory(vm, 1, 2)
    check_equal(path, [(1, 2), (1, 1), (0, 0)], "priority order not respected (straight must beat diagonal)")


def test_trajectory_priority_up_before_right():
    # from (2,0): up (1,0)=3 and right (2,1)=4? make a tie: goal in the centre of a 3x3
    vm = build_value_map([[0, 0, 0], [0, 2, 0], [0, 0, 0]])
    # start (0,0): only the diagonal reaches the goal in one step
    check_equal(extract_trajectory(vm, 0, 0), [(0, 0), (1, 1)], "corner start should go diagonally to the goal")
    # 5x5 open map, goal (2,2), start (4,2): up is the only way and must be taken
    grid = [[0] * 5 for _ in range(5)]
    grid[2][2] = 2
    vm = build_value_map(grid)
    check_equal(extract_trajectory(vm, 4, 2), [(4, 2), (3, 2), (2, 2)], "straight-up path expected")
    # start (4,4): only the diagonal gets closer
    check_equal(extract_trajectory(vm, 4, 4), [(4, 4), (3, 3), (2, 2)], "diagonal path expected")


def test_trajectory_start_is_goal():
    path = extract_trajectory(PDF_VALUE_MAP, 2, 17)
    check_equal(path, [(2, 17)], "start == goal should give a one-cell trajectory")


def test_trajectory_start_on_obstacle():
    path = extract_trajectory(PDF_VALUE_MAP, 0, 0)          # border wall
    check_equal(path, [], "start on an obstacle should give an empty trajectory")
    path = extract_trajectory(PDF_VALUE_MAP, 6, 4)          # inner obstacle block
    check_equal(path, [], "start on an inner obstacle should give an empty trajectory")


def test_trajectory_enclosed_start():
    grid = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 0, 1, 1, 1, 0, 1],
        [1, 0, 1, 0, 1, 0, 1],      # (3,3) is free but walled in
        [1, 0, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 2, 0, 1],
        [1, 1, 1, 1, 1, 1, 1],
    ]
    vm = build_value_map(grid)
    check_equal(extract_trajectory(vm, 3, 3), [], "enclosed start should give an empty trajectory")
    # and the outside is still solvable
    check(len(extract_trajectory(vm, 1, 1)) > 0, "a reachable start should still get a path")


def test_trajectory_no_path():
    grid = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 1],
        [1, 0, 0, 1, 0, 0, 1],
        [1, 0, 0, 1, 0, 2, 1],
        [1, 1, 1, 1, 1, 1, 1],
    ]
    vm = build_value_map(grid)
    check_equal(extract_trajectory(vm, 1, 1), [], "no path to the goal should give an empty trajectory")


def test_trajectory_out_of_bounds_start():
    for (r, c) in [(-1, 2), (2, -1), (14, 2), (2, 20), (100, 100)]:
        check_equal(extract_trajectory(PDF_VALUE_MAP, r, c), [], "out-of-map start (%d,%d) should give []" % (r, c))


def test_trajectory_every_start_in_pdf_map_is_optimal():
    """Stress test: from EVERY reachable free cell the path must be valid and optimal."""
    count = 0
    for r in range(len(PDF_VALUE_MAP)):
        for c in range(len(PDF_VALUE_MAP[0])):
            if PDF_VALUE_MAP[r][c] >= 2:
                path = extract_trajectory(PDF_VALUE_MAP, r, c)
                check_valid_path(PDF_VALUE_MAP, path, (r, c), "start (%d,%d)" % (r, c))
                count += 1
    check(count > 100, "stress test ran on too few cells")


def test_trajectory_does_not_modify_value_map():
    vm = copy_grid(PDF_VALUE_MAP)
    extract_trajectory(vm, 12, 1)
    check_equal(vm, PDF_VALUE_MAP, "extract_trajectory changed the value_map")


# ----------------------------------------------------------------------------
# PART C - the final planner() (Role 5) end to end
# ----------------------------------------------------------------------------

def test_planner_matches_pdf_example_exactly():
    grid = pdf_map()
    start = (PDF_START_1BASED[0] - 1, PDF_START_1BASED[1] - 1)
    vm, path = planner_call(grid, start[0], start[1])
    diff = first_difference(vm, PDF_VALUE_MAP)
    check(diff is None, "planner value_map differs from the PDF at (row, col, got, expected) = %s" % (diff,))
    check_equal(path, to_zero_based(PDF_TRAJECTORY_1BASED), "planner trajectory differs from the PDF (0-based shown)")


def test_planner_output_format_in_pdf_convention():
    if not PLANNER_ONE_BASED:
        raise Skip("planner is 0-based; the PDF-format check does not apply")
    if not HAVE_PLANNER:
        raise Skip("planner.py not found yet (Role 5)")
    vm, path = planner(pdf_map(), 13, 2)
    check_equal([tuple(p) for p in path], PDF_TRAJECTORY_1BASED, "trajectory must be printed exactly like the PDF (1-based)")
    check_equal(tuple(path[0]), PDF_START_1BASED, "first point must be the start (13, 2)")
    check_equal(tuple(path[-1]), PDF_GOAL_1BASED, "last point must be the goal (3, 18)")


def test_planner_does_not_modify_input_map():
    grid = pdf_map()
    before = copy_grid(grid)
    planner_call(grid, 12, 1)
    check_equal(grid, before, "planner changed the input map")


def test_planner_start_on_obstacle():
    vm, path = planner_call(pdf_map(), 0, 0)
    check_equal(path, [], "start on an obstacle should give an empty trajectory")
    check_equal(first_difference(vm, PDF_VALUE_MAP), None, "value_map should still be computed")


def test_planner_enclosed_start():
    # (2,2) is a free cell walled in by obstacles; the goal is elsewhere
    grid = [
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 0, 1, 2, 1],
        [1, 1, 1, 1, 0, 1],
        [1, 1, 1, 1, 1, 1],
    ]
    vm, path = planner_call(grid, 2, 2)
    check_equal(path, [], "enclosed start should give an empty trajectory")


def test_planner_no_path():
    grid = [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 1],
        [1, 0, 0, 1, 0, 0, 1],
        [1, 0, 0, 1, 0, 2, 1],
        [1, 1, 1, 1, 1, 1, 1],
    ]
    vm, path = planner_call(grid, 1, 1)
    check_equal(path, [], "no path to the goal should give an empty trajectory")


def test_planner_different_goal_position():
    grid = pdf_map()
    grid[2][17] = 0          # remove the old goal
    grid[12][11] = 2         # new goal at the bottom, next to the old start row
    vm, path = planner_call(grid, 2, 17)
    check(vm[12][11] == 2, "new goal must hold the value 2")
    check_valid_path(vm, path, (2, 17), "different goal")
    check_equal(path[-1], (12, 11), "trajectory must end at the new goal")


def test_planner_goal_in_each_corner_of_free_area():
    # move the goal to each corner of the free area; start from the opposite side
    cases = [((1, 1), (12, 18)), ((1, 18), (12, 1)), ((12, 1), (1, 18)), ((12, 18), (1, 1))]
    for (goal, start) in cases:
        grid = pdf_map()
        grid[2][17] = 0
        grid[goal[0]][goal[1]] = 2
        vm, path = planner_call(grid, start[0], start[1])
        check_valid_path(vm, path, start, "goal %s" % (goal,))
        check_equal(path[-1], goal, "trajectory must end at the goal %s" % (goal,))


def test_planner_start_equals_goal():
    vm, path = planner_call(pdf_map(), 2, 17)
    check_equal(path, [(2, 17)], "start == goal should give a one-cell trajectory")


def test_planner_big_maze():
    try:
        import scipy.io
    except ImportError:
        raise Skip("scipy is not installed (needed only to read maze.mat)")
    mat_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maze.mat")
    if not os.path.exists(mat_path):
        raise Skip("maze.mat not found next to tests.py")
    raw = scipy.io.loadmat(mat_path)["map"]
    grid = [[int(v) for v in row] for row in raw]
    goal = None
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c] == 2:
                goal = (r, c)
    check(goal is not None, "maze.mat has no goal cell (2)")
    start_row = 45 - 1 if PLANNER_ONE_BASED else 45
    start_col = 4 - 1 if PLANNER_ONE_BASED else 4
    vm, path = planner_call(grid, start_row, start_col)
    check(len(path) > 0, "no trajectory found for planner(map, 45, 4) on the big maze")
    check_valid_path(vm, path, (start_row, start_col), "big maze")
    check_equal(path[-1], goal, "big maze trajectory must end at the goal")


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------

def run_all():
    tests = []
    for name in sorted(globals()):
        if name.startswith("test_") and callable(globals()[name]):
            tests.append(name)
    # keep the file order (A, B, C) instead of alphabetical
    order = {}
    source_names = [n for n in globals() if n.startswith("test_")]
    i = 0
    for n in source_names:
        order[n] = i
        i += 1
    tests.sort(key=lambda n: order[n])

    passed = 0
    failed = 0
    skipped = 0
    for name in tests:
        try:
            globals()[name]()
            print("PASS  " + name)
            passed += 1
        except Skip as s:
            print("SKIP  %s  (%s)" % (name, s))
            skipped += 1
        except AssertionError as e:
            print("FAIL  %s\n      %s" % (name, e))
            failed += 1
        except Exception as e:
            print("ERROR %s\n      %s: %s" % (name, type(e).__name__, e))
            failed += 1
    print("-" * 60)
    print("passed: %d   failed: %d   skipped: %d" % (passed, failed, skipped))
    if not HAVE_PLANNER:
        print("NOTE: planner.py was not found, so the end-to-end tests were skipped.")
    return failed


if __name__ == "__main__":
    sys.exit(1 if run_all() else 0)
