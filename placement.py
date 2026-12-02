"""Score all legal landing positions for a Tetris piece with a NEAT network."""

from tetris_game import HEIGHT, WIDTH, rotated

FEATURES = ('cleared_lines', 'aggregate_height', 'holes', 'bumpiness', 'maximum_height', 'well_depth')


def rotations(shape):
    seen = set()
    for turn in range(4):
        key = tuple(tuple(row) for row in shape)
        if key not in seen:
            seen.add(key)
            yield turn, key
        shape = rotated(shape, 1)


def landing_features(board, shape, x):
    """Return (landing row, features) or None when the placement is blocked."""
    if board.collides(shape, x, 0):
        return None
    y = 0
    while not board.collides(shape, x, y + 1):
        y += 1
    rows = [row[:] for row in board.cells]
    for cy, row in enumerate(shape):
        for cx, value in enumerate(row):
            if value:
                rows[y + cy][x + cx] = value
    remaining = [row for row in rows if 0 in row]
    cleared = HEIGHT - len(remaining)
    rows = [[0] * WIDTH for _ in range(cleared)] + remaining
    heights = []
    holes = 0
    for x0 in range(WIDTH):
        first = next((y0 for y0 in range(HEIGHT) if rows[y0][x0]), HEIGHT)
        heights.append(HEIGHT - first)
        holes += sum(rows[y0][x0] == 0 for y0 in range(first, HEIGHT))
    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(WIDTH - 1))
    wells = sum(max(0, min(heights[i - 1] if i else HEIGHT,
                           heights[i + 1] if i < WIDTH - 1 else HEIGHT) - heights[i])
                for i in range(WIDTH))
    return y, (cleared, sum(heights), holes, bumpiness, max(heights), wells)


def best_placement(board, network):
    best = None
    best_score = float('-inf')
    for turn, shape in rotations(board.shape):
        for x in range(WIDTH - len(shape[0]) + 1):
            result = landing_features(board, shape, x)
            if result is None:
                continue
            y, features = result
            score = network.activate(features)[0]
            if score > best_score:
                best_score = score
                best = (shape, x, turn, y)
    return best
