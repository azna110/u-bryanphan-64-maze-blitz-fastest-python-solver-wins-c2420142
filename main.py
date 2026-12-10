"""64-Maze Blitz solver: shortest path in each maze of a batch.

Reads a batch of mazes and writes one shortest-path length per maze
(-1 when the exit cannot be reached).

Input layout (from the brief): first line T, then per maze a line
"R C" followed by R lines of exactly C characters ('.', '#', 'S', 'E').

How it is run by the grader: the program reads the batch from the
single file in /input/ and writes the answers to /output/<id>.out.
For local use it also accepts `main.py <input> [output]`, and falls
back to standard input / standard output when no /input file exists.

Algorithm: bidirectional breadth-first search on a flat grid padded
with a one-cell wall border, so neighbour lookups never need bounds
checks and rows can never run together.  The grid is a bytearray
(1 = wall, 0 = open) built with a C-speed bytes translation; the two
searches keep plain integer distance lists and plain list frontiers,
expanding one layer from each side in turn. The searches meet as
soon as one side reaches a cell the other side has already priced,
which keeps open grids far cheaper than a one-sided search and
shuts quickly when one end sits in a small walled pocket.  No randomness,
no clock, no network; standard library only.
"""

import os
import sys

# Byte translation for a maze row: '.' open, '#' wall, 'S'/'E' open.
_ROW = bytes.maketrans(b".#SE", b"\x00\x01\x00\x00")


def solve_maze(rows, rows_n, cols_n):
    """Shortest S->E distance in one maze, or -1 if unreachable."""
    width = cols_n + 2
    size = width * (rows_n + 2)

    # Flat grid, 1 = wall. The border stays all walls.
    grid = bytearray(b"\x01") * size
    start = -1
    goal = -1
    for r in range(rows_n):
        row = rows[r]
        base = (r + 1) * width + 1
        grid[base:base + cols_n] = row.translate(_ROW)
        at = row.find(b"S")
        if at >= 0:
            start = base + at
        at = row.find(b"E")
        if at >= 0:
            goal = base + at

    dist_s = [-1] * size
    dist_e = [-1] * size
    dist_s[start] = 0
    dist_e[goal] = 0
    front_s = [start]
    front_e = [goal]
    depth_s = 0
    depth_e = 0

    # Expand one layer from each side in turn. Strict alternation
    # matters: expanding the smaller frontier several layers ahead
    # could report a first meeting that is longer than the true
    # shortest path, because the other side has not priced its
    # nearer cells yet. With one layer at a time, the first meeting
    # found is a shortest path. Either frontier running out means
    # the exit is unreachable.
    while front_s and front_e:
        nxt = []
        depth = depth_s + 1
        for cell in front_s:
            nxt_cell = cell - 1
            if not grid[nxt_cell] and dist_s[nxt_cell] < 0:
                if dist_e[nxt_cell] >= 0:
                    return depth + dist_e[nxt_cell]
                dist_s[nxt_cell] = depth
                nxt.append(nxt_cell)
            nxt_cell = cell + 1
            if not grid[nxt_cell] and dist_s[nxt_cell] < 0:
                if dist_e[nxt_cell] >= 0:
                    return depth + dist_e[nxt_cell]
                dist_s[nxt_cell] = depth
                nxt.append(nxt_cell)
            nxt_cell = cell - width
            if not grid[nxt_cell] and dist_s[nxt_cell] < 0:
                if dist_e[nxt_cell] >= 0:
                    return depth + dist_e[nxt_cell]
                dist_s[nxt_cell] = depth
                nxt.append(nxt_cell)
            nxt_cell = cell + width
            if not grid[nxt_cell] and dist_s[nxt_cell] < 0:
                if dist_e[nxt_cell] >= 0:
                    return depth + dist_e[nxt_cell]
                dist_s[nxt_cell] = depth
                nxt.append(nxt_cell)
        front_s = nxt
        depth_s = depth
        if not front_s:
            break
        nxt = []
        depth = depth_e + 1
        for cell in front_e:
            nxt_cell = cell - 1
            if not grid[nxt_cell] and dist_e[nxt_cell] < 0:
                if dist_s[nxt_cell] >= 0:
                    return depth + dist_s[nxt_cell]
                dist_e[nxt_cell] = depth
                nxt.append(nxt_cell)
            nxt_cell = cell + 1
            if not grid[nxt_cell] and dist_e[nxt_cell] < 0:
                if dist_s[nxt_cell] >= 0:
                    return depth + dist_s[nxt_cell]
                dist_e[nxt_cell] = depth
                nxt.append(nxt_cell)
            nxt_cell = cell - width
            if not grid[nxt_cell] and dist_e[nxt_cell] < 0:
                if dist_s[nxt_cell] >= 0:
                    return depth + dist_s[nxt_cell]
                dist_e[nxt_cell] = depth
                nxt.append(nxt_cell)
            nxt_cell = cell + width
            if not grid[nxt_cell] and dist_e[nxt_cell] < 0:
                if dist_s[nxt_cell] >= 0:
                    return depth + dist_s[nxt_cell]
                dist_e[nxt_cell] = depth
                nxt.append(nxt_cell)
        front_e = nxt
        depth_e = depth

    return -1


def solve_all(data):
    """Solve every maze in one input batch; returns a list of answers."""
    tokens = data.split()
    total = int(tokens[0])
    pos = 1
    answers = []
    for _ in range(total):
        rows_n = int(tokens[pos])
        cols_n = int(tokens[pos + 1])
        pos += 2
        rows = tokens[pos:pos + rows_n]
        pos += rows_n
        answers.append(solve_maze(rows, rows_n, cols_n))
    return answers


def pick_paths(argv):
    """Return (input_path, output_path); None means stdin / stdout."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) == 2:
        return argv[1], None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    inputs = [name for name in names if name.endswith(".in")]
    if inputs:
        name = inputs[0]
        return "/input/" + name, "/output/" + name[:-3] + ".out"
    return None, None


def main(argv):
    in_path, out_path = pick_paths(argv)
    if in_path is None:
        data = sys.stdin.buffer.read()
    else:
        with open(in_path, "rb") as handle:
            data = handle.read()
    answers = solve_all(data)
    text = "\n".join(str(value) for value in answers) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "wb") as handle:
            handle.write(text.encode("ascii"))


if __name__ == "__main__":
    main(sys.argv)
