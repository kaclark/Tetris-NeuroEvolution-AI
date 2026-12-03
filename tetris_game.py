"""Shared rules for human and trained NEAT player in a browser match."""

import json
import random

from model_io import load_export

WIDTH = 10
HEIGHT = 24
MATCH_PIECES = 80
SHAPES = (
    ((0, 1, 0), (1, 1, 1)),
    ((0, 2, 2), (2, 2, 0)),
    ((3, 3, 0), (0, 3, 3)),
    ((4, 0, 0), (4, 4, 4)),
    ((0, 0, 5), (5, 5, 5)),
    ((6, 6, 6, 6),),
    ((7, 7), (7, 7)),
)


def rotated(shape, direction):
    """The original game's 'clockwise' action uses numpy.rot90 (CCW)."""
    if direction == 1:
        return tuple(tuple(column) for column in reversed(tuple(zip(*shape))))
    return tuple(tuple(column) for column in zip(*reversed(shape)))


class Board:
    def __init__(self, pieces):
        self.pieces = pieces
        self.cells = [[0] * WIDTH for _ in range(HEIGHT)]
        self.score = 0
        self.placed = 0
        self.over = False
        self.index = 0
        self.spawn()

    def spawn(self):
        self.shape_id = self.pieces[self.index]
        self.index += 1
        self.shape = SHAPES[self.shape_id]
        self.x = (WIDTH - len(self.shape[0])) // 2
        self.y = 0
        self.rotation = 1
        if self.collides(self.shape, self.x, self.y):
            self.over = True

    def collides(self, shape, x, y):
        for cy, row in enumerate(shape):
            for cx, value in enumerate(row):
                if value and (x + cx < 0 or x + cx >= WIDTH or y + cy >= HEIGHT or
                              y + cy >= 0 and self.cells[y + cy][x + cx]):
                    return True
        return False

    def action(self, move):
        if self.over:
            return
        if move in ('left', 'right'):
            new_x = self.x + (-1 if move == 'left' else 1)
            if not self.collides(self.shape, new_x, self.y):
                self.x = new_x
        elif move in ('rotate_left', 'rotate_right'):
            direction = 1 if move == 'rotate_left' else -1
            shape = rotated(self.shape, direction)
            if not self.collides(shape, self.x, self.y):
                self.shape = shape
                self.rotation = (self.rotation + (1 if direction == 1 else -1) - 1) % 4 + 1
        elif move == 'down':
            self.drop()
        elif move == 'hard_drop':
            while not self.collides(self.shape, self.x, self.y + 1):
                self.y += 1
            self.lock()

    def drop(self):
        if self.over:
            return
        if self.collides(self.shape, self.x, self.y + 1):
            self.lock()
        else:
            self.y += 1

    def lock(self):
        for cy, row in enumerate(self.shape):
            for cx, value in enumerate(row):
                if value:
                    self.cells[self.y + cy][self.x + cx] = value
        remaining = [row for row in self.cells if 0 in row]
        cleared = HEIGHT - len(remaining)
        self.cells = [[0] * WIDTH for _ in range(cleared)] + remaining
        self.score += cleared
        self.placed += 1
        self.spawn()

    def observation(self):
        """The original model's 283 inputs, including its offset indexing convention."""
        shape = [int(self.shape_id == i) for i in range(7)]
        rotation = [int(self.rotation == i + 1) for i in range(4)]
        x = [0] * 9
        y = [0] * 23
        x[(self.x - 1) % 9] = 1
        y[(self.y - 1) % 23] = 1
        grid = [int(cell != 0) for row in self.cells for cell in row]
        return shape + rotation + x + y + grid

    def state(self):
        next_piece = self.pieces[self.index]
        return {'cells': self.cells, 'shape': self.shape, 'x': self.x, 'y': self.y,
                'score': self.score, 'placed': self.placed, 'over': self.over,
                'done': self.over or self.placed >= MATCH_PIECES,
                'next': next_piece, 'next_shape': SHAPES[next_piece]}


class PieceSequence:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.values = []

    def __getitem__(self, index):
        while len(self.values) <= index:
            self.values.append(self.rng.randrange(7))
        return self.values[index]


class Match:
    def __init__(self, model):
        self.network = load_export(model)
        self.policy = model.get('policy', 'legacy')
        self.ai_target_index = -1
        self.seed = None
        self.paused = False
        self.human_soft_drop = False
        self.started = False
        self.tick_count = 0
        self.human = None
        self.ai = None

    def start(self, seed=None):
        self.seed = random.SystemRandom().randrange(2**32) if seed is None else int(seed)
        sequence = PieceSequence(self.seed)
        self.human = Board(sequence)
        self.ai = Board(sequence)
        self.paused = False
        self.human_soft_drop = False
        self.started = True
        self.tick_count = 0
        self.ai_target_index = -1
        return self.state()

    def step(self):
        if not self.started or self.paused or self.finished:
            return self.state()
        if not self.ai.over and self.ai.placed < MATCH_PIECES:
            if self.policy == 'placement':
                if self.ai_target_index != self.ai.index:
                    from placement import best_placement
                    target = best_placement(self.ai, self.network)
                    if target is None:
                        self.ai.over = True
                    else:
                        self.ai.shape, self.ai.x, turn, _ = target
                        self.ai.rotation = turn + 1
                        self.ai_target_index = self.ai.index
            else:
                scores = self.network.activate(self.ai.observation())
                # Match run.py: initial maximum is zero; nonpositive outputs mean no action.
                action = max(range(5), key=lambda i: scores[i])
                if scores[action] > 0:
                    self.ai.action(('none', 'left', 'right', 'rotate_left', 'rotate_right')[action])
            if not self.ai.over:
                if self.policy == 'placement':
                    for _ in range(4):
                        if self.ai.over or self.ai.placed >= MATCH_PIECES:
                            break
                        self.ai.drop()
                        if self.ai.index != self.ai_target_index:
                            break
                else:
                    self.ai.drop()
        if not self.human.over and self.human.placed < MATCH_PIECES:
            piece_index = self.human.index
            for _ in range(4 if self.human_soft_drop else 1):
                self.human.drop()
                if self.human.over or self.human.index != piece_index:
                    break
        self.tick_count += 1
        return self.state()

    @property
    def finished(self):
        return self.started and (self.human.over or self.human.placed >= MATCH_PIECES) and (self.ai.over or self.ai.placed >= MATCH_PIECES)

    def command(self, request_json):
        request = json.loads(request_json)
        command = request.get('command')
        if command == 'start':
            self.start(request.get('seed'))
        elif command == 'step':
            self.step()
        elif command == 'pause' and self.started and not self.finished:
            self.paused = not self.paused
            self.human_soft_drop = False
        elif command == 'soft_drop':
            active = request.get('active')
            if not isinstance(active, bool):
                raise ValueError('Soft drop requires an active flag')
            allowed = self.started and not self.paused and not self.finished and not self.human.over and self.human.placed < MATCH_PIECES
            was_held = self.human_soft_drop
            self.human_soft_drop = active if allowed else False
            if self.human_soft_drop and not was_held:
                self.human.action('down')
        elif command == 'move' and self.started and not self.paused and not self.finished and self.human.placed < MATCH_PIECES and not self.human.over:
            if request.get('move') not in ('left', 'right', 'rotate_left', 'rotate_right', 'down', 'hard_drop'):
                raise ValueError('Unknown move')
            self.human.action(request['move'])
        elif command != 'state':
            raise ValueError('Unknown command')
        return json.dumps({'state': self.state()})

    def state(self):
        lead = 0 if not self.started else self.human.score - self.ai.score
        return {'started': self.started, 'paused': self.paused, 'finished': self.finished,
                'seed': self.seed, 'ticks': self.tick_count, 'lead': lead, 'piece_limit': MATCH_PIECES,
                'soft_drop': self.human_soft_drop,
                'human': self.human.state() if self.started else None,
                'ai': self.ai.state() if self.started else None}
