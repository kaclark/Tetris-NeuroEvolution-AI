"""Export the repository's trusted NEAT pickle to a portable graph."""

import pickle
from pathlib import Path

import neat
from neat.activations import ActivationFunctionSet
from neat.aggregations import AggregationFunctionSet


def export_network(path: Path):
    # Pickle is read only at build time from a trusted local file.
    with path.open('rb') as source:
        network = pickle.load(source)
    if not isinstance(network, neat.nn.FeedForwardNetwork):
        raise ValueError('Expected a trained NEAT feed-forward network')
    dimensions = (len(network.input_nodes), len(network.output_nodes))
    if dimensions not in ((283, 5), (6, 1)):
        raise ValueError('Model must be a legacy action model or a placement model')
    activations = ActivationFunctionSet().functions
    aggregations = AggregationFunctionSet().functions

    def name_for(function, options):
        for name, candidate in options.items():
            if function is candidate:
                return name
        raise ValueError(f'Unsupported NEAT function: {function!r}')

    return {
        'format': 1,
        'policy': 'placement' if dimensions == (6, 1) else 'legacy',
        'inputs': network.input_nodes,
        'outputs': network.output_nodes,
        'nodes': [
            {'id': node, 'activation': name_for(activation, activations),
             'aggregation': name_for(aggregation, aggregations),
             'bias': bias, 'response': response, 'links': links}
            for node, activation, aggregation, bias, response, links in network.node_evals
        ],
    }


def load_export(data):
    dimensions = (len(data.get('inputs', [])), len(data.get('outputs', [])))
    if data.get('format') != 1 or (data.get('policy', 'legacy'), dimensions) not in (
            ('legacy', (283, 5)), ('placement', (6, 1))):
        raise ValueError('Invalid Tetris model graph')
    activations = ActivationFunctionSet()
    aggregations = AggregationFunctionSet()
    nodes = [(node['id'], activations.get(node['activation']),
              aggregations.get(node['aggregation']), node['bias'], node['response'],
              node['links']) for node in data['nodes']]
    return neat.nn.FeedForwardNetwork(data['inputs'], data['outputs'], nodes)
