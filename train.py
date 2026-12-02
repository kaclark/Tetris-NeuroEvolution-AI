"""Train placement-scoring NEAT Tetris players and benchmark saved models."""

import argparse
from multiprocessing import get_context
from pathlib import Path
import pickle
import random

import neat

from placement import best_placement
from tetris_game import Board, PieceSequence

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'data' / 'PlacementNEAT'
HEURISTIC_WEIGHTS = (0.76, -0.51, -0.36, -0.18, -0.05, -0.05)


def load_config():
    return neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                       neat.DefaultSpeciesSet, neat.DefaultStagnation, str(CONFIG))


def load_network(path):
    with Path(path).open('rb') as source:
        model = pickle.load(source)  # Load only models you trust.
    if not isinstance(model, neat.nn.FeedForwardNetwork):
        raise ValueError('Expected a saved NEAT feed-forward network')
    return model


def play(network, seed, max_pieces=400, max_ticks=2000):
    board = Board(PieceSequence(seed))
    if len(network.input_nodes) == 6 and len(network.output_nodes) == 1:
        for _ in range(max_pieces):
            if board.over:
                break
            target = best_placement(board, network)
            if target is None:
                board.over = True
                break
            board.shape, board.x, turn, _ = target
            board.rotation = turn + 1
            board.action('hard_drop')
    elif len(network.input_nodes) == 283 and len(network.output_nodes) == 5:
        for _ in range(max_ticks):
            if board.over:
                break
            output = network.activate(board.observation())
            action = max(range(5), key=lambda index: output[index])
            if output[action] > 0:
                board.action(('none', 'left', 'right', 'rotate_left', 'rotate_right')[action])
            board.drop()
    else:
        raise ValueError('Unknown Tetris model architecture')
    return board


def evaluate(network, seeds, max_pieces, max_ticks=2000):
    boards = [play(network, seed, max_pieces, max_ticks) for seed in seeds]
    return (sum(board.score for board in boards) / len(boards),
            sum(board.placed for board in boards) / len(boards),
            sum(board.over for board in boards) / len(boards))


def genome_fitness(genome, config, seeds, max_pieces):
    network = neat.nn.FeedForwardNetwork.create(genome, config)
    boards = [play(network, seed, max_pieces) for seed in seeds]
    # Cleared lines lead fitness; pieces and clean stacks break close ties.
    return sum(board.score + board.placed * 0.02 -
               sum(cell != 0 for row in board.cells for cell in row) * 0.00001
               for board in boards) / len(boards)


def seed_population(population, config):
    """Start NEAT near a working linear placement policy, then evolve it."""
    for genome in population.population.values():
        for index, weight in enumerate(HEURISTIC_WEIGHTS, start=1):
            connection = genome.connections[(-index, 0)]
            connection.weight = weight + random.gauss(0, abs(weight) * 0.28 + 0.02)
            connection.enabled = True
        genome.nodes[0].bias = 0.0
    first = next(iter(population.population.values()))
    for index, weight in enumerate(HEURISTIC_WEIGHTS, start=1):
        first.connections[(-index, 0)].weight = weight
    return neat.nn.FeedForwardNetwork.create(first, config)


def train(args):
    random.seed(args.seed)
    config = load_config()
    if args.population:
        config.pop_size = args.population
    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    seed_network = seed_population(population, config)
    validation = [args.seed + 1_000_000 + i for i in range(args.validation_games)]
    best_network = seed_network
    best_score = evaluate(seed_network, validation, args.max_pieces)[0]
    print(f'Seed policy: {best_score:.1f} validation lines/game')
    generation = 0

    def evaluate_generation(genomes, current_config):
        nonlocal generation, best_network, best_score
        seeds = [args.seed + generation * args.games + i for i in range(args.games)]
        tasks = [(genome, current_config, seeds, args.max_pieces) for _, genome in genomes]
        if pool is None:
            fitnesses = [genome_fitness(*task) for task in tasks]
        else:
            fitnesses = pool.starmap(genome_fitness, tasks)
        for (_, genome), fitness in zip(genomes, fitnesses):
            genome.fitness = fitness
        champion = max((genome for _, genome in genomes), key=lambda item: item.fitness)
        network = neat.nn.FeedForwardNetwork.create(champion, current_config)
        score = evaluate(network, validation, args.max_pieces)[0]
        if score > best_score:
            best_network, best_score = network, score
            print(f'New validation best: {score:.1f} lines/game')
        generation += 1

    if args.workers > 1:
        with get_context('fork').Pool(args.workers) as pool:
            population.run(evaluate_generation, args.generations)
    else:
        pool = None
        population.run(evaluate_generation, args.generations)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as file:
        pickle.dump(best_network, file)
    held_out = [args.seed + 2_000_000 + i for i in range(args.held_out_games)]
    lines, pieces, topouts = evaluate(best_network, held_out, args.max_pieces)
    print(f'Saved {output}; held-out: {lines:.1f} lines/game, {pieces:.1f} pieces/game, '
          f'{topouts:.0%} top-outs over {len(held_out)} games')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    training = sub.add_parser('train', help='evolve a placement model')
    training.add_argument('--generations', type=int, default=20)
    training.add_argument('--games', type=int, default=2, help='training games per genome')
    training.add_argument('--validation-games', type=int, default=3)
    training.add_argument('--held-out-games', type=int, default=10)
    training.add_argument('--population', type=int)
    training.add_argument('--workers', type=int, default=4)
    training.add_argument('--max-pieces', type=int, default=200)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--output', default=str(ROOT / 'data' / 'champion.pickle'))
    testing = sub.add_parser('evaluate', help='measure a saved model on seeded games')
    testing.add_argument('--model', default=str(ROOT / 'data' / 'champion.pickle'))
    testing.add_argument('--games', type=int, default=100)
    testing.add_argument('--max-pieces', type=int, default=400)
    testing.add_argument('--max-ticks', type=int, default=2000)
    testing.add_argument('--seed', type=int, default=9001)
    args = parser.parse_args()
    if args.command == 'train':
        if min(args.generations, args.games, args.validation_games, args.held_out_games,
               args.workers, args.max_pieces, args.population or 1) < 1:
            parser.error('all counts must be positive')
        train(args)
    else:
        if min(args.games, args.max_pieces, args.max_ticks) < 1:
            parser.error('all counts must be positive')
        seeds = [args.seed + i for i in range(args.games)]
        lines, pieces, topouts = evaluate(load_network(args.model), seeds, args.max_pieces, args.max_ticks)
        print(f'{lines:.1f} lines/game, {pieces:.1f} pieces/game, {topouts:.0%} top-outs '
              f'over {args.games} held-out games')


if __name__ == '__main__':
    main()
