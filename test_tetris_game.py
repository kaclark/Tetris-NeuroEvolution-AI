"""Regression checks for the browser match and saved-model compatibility."""

import json
import unittest
from pathlib import Path

from model_io import export_network, load_export
from placement import best_placement
from tetris_game import Board, Match, PieceSequence, SHAPES, rotated, MATCH_PIECES
from train import load_network, evaluate


class TetrisMatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = export_network(Path(__file__).parent / 'data' / 'legend.pickle')
        cls.champion = export_network(Path(__file__).parent / 'data' / 'champion.pickle')

    def test_exported_network_matches_original(self):
        import pickle
        with (Path(__file__).parent / 'data' / 'legend.pickle').open('rb') as source:
            original = pickle.load(source)
        board = Board(PieceSequence(42))
        inputs = board.observation()
        self.assertEqual(len(inputs), 283)
        expected = original.activate(inputs)
        actual = load_export(self.model).activate(inputs)
        self.assertEqual(actual, expected)

    def test_shared_sequence_despite_different_play(self):
        match = Match(self.model)
        match.start(42)
        first = match.human.shape_id
        self.assertEqual(first, match.ai.shape_id)
        match.human.action('hard_drop')
        self.assertEqual(match.human.shape_id, match.ai.pieces[1])
        self.assertEqual(match.ai.shape_id, first)
        self.assertEqual(match.human.pieces, match.ai.pieces)

    def test_rotation_and_line_clear(self):
        self.assertEqual(rotated(SHAPES[0], 1), ((0, 1), (1, 1), (0, 1)))
        board = Board(PieceSequence(1))
        board.cells[-1] = [1] * 9 + [0]
        board.shape = ((1,),)
        board.x = 9
        board.y = 23
        board.drop()
        self.assertEqual(board.score, 1)
        self.assertEqual(board.cells[-1], [0] * 10)

    def test_match_finishes_and_compares_scores(self):
        match = Match(self.model)
        match.start(42)
        for _ in range(1000):
            match.step()
            if match.finished:
                break
        self.assertTrue(match.finished)
        self.assertEqual(match.state()['lead'], match.human.score - match.ai.score)
        self.assertGreater(match.ai.placed, 0)

    def test_trained_placement_model_plays_full_match(self):
        self.assertEqual(self.champion['policy'], 'placement')
        network = load_export(self.champion)
        match = Match(self.champion)
        match.start(42)
        target = best_placement(match.ai, network)
        match.step()
        self.assertEqual(match.ai.shape, target[0])
        self.assertEqual(match.ai.x, target[1])
        for _ in range(1000):
            if not match.human.over and match.human.placed < MATCH_PIECES:
                match.human.action('hard_drop')
            match.step()
            if match.finished:
                break
        self.assertTrue(match.finished)
        self.assertEqual(match.ai.placed, MATCH_PIECES)
        self.assertGreater(match.ai.score, 10)

    def test_champion_beats_legacy_on_fixed_seeds(self):
        seeds = list(range(9001, 9006))
        champion = load_network(Path(__file__).parent / 'data' / 'champion.pickle')
        legacy = load_network(Path(__file__).parent / 'data' / 'legend.pickle')
        self.assertGreater(evaluate(champion, seeds, MATCH_PIECES)[0],
                           evaluate(legacy, seeds, MATCH_PIECES)[0] + 10)

    def test_counterclockwise_rotation_stays_in_place(self):
        board = Board(PieceSequence(42))
        board.shape = SHAPES[0]
        before = (board.x, board.y)
        board.action('rotate_left')
        self.assertEqual(board.shape, rotated(SHAPES[0], 1))
        self.assertEqual((board.x, board.y), before)

    def test_holding_down_speeds_fall_until_release(self):
        match = Match(self.champion)
        match.start(42)
        match.command(json.dumps({'command': 'soft_drop', 'active': True}))
        self.assertEqual(match.human.y, 1)
        match.step()
        self.assertEqual(match.human.y, 5)
        match.command(json.dumps({'command': 'soft_drop', 'active': False}))
        match.step()
        self.assertEqual(match.human.y, 6)


if __name__ == '__main__':
    unittest.main()
