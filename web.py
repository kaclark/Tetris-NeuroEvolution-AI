"""Build a static browser game with the trained NEAT model and Pyodide runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import neat

from model_io import export_network

ROOT = Path(__file__).resolve().parent


def build_site(output=ROOT / 'dist', model=ROOT / 'data' / 'champion.pickle'):
    output = Path(output).resolve()
    model = Path(model).resolve()
    if output == ROOT or output.is_relative_to(ROOT / 'web'):
        raise ValueError('Choose a separate output directory')
    graph = export_network(model)
    digest = hashlib.sha256()
    for source in sorted((ROOT / 'web').iterdir()):
        if source.is_file():
            digest.update(source.name.encode())
            digest.update(source.read_bytes())
    for name in ('model_io.py', 'tetris_game.py', 'placement.py'):
        digest.update((ROOT / name).read_bytes())
    digest.update(json.dumps(graph, sort_keys=True).encode())
    version = digest.hexdigest()[:12]
    output.mkdir(parents=True, exist_ok=True)
    for path in (ROOT / 'web').iterdir():
        if path.is_file():
            if path.name in ('index.html', 'app.js', 'sw.js'):
                (output / path.name).write_text(path.read_text().replace('BUILD_VERSION', version))
            else:
                shutil.copy2(path, output / path.name)
    runtime = output / 'runtime'
    runtime.mkdir(exist_ok=True)
    for name in ('model_io.py', 'tetris_game.py', 'placement.py'):
        shutil.copy2(ROOT / name, runtime / name)
    package = Path(neat.__file__).parent
    with ZipFile(runtime / 'neat.zip', 'w', ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob('*.py')):
            archive.write(path, str(Path('neat') / path.relative_to(package)))
    (runtime / 'model.json').write_text(json.dumps(graph, allow_nan=False))
    (runtime / 'manifest.json').write_text(json.dumps({'format': 1, 'name': model.name,
        'inputs': len(graph['inputs']), 'outputs': len(graph['outputs'])}) + '\n')
    print(f'Built {output} from {model} (asset version {version})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist')
    parser.add_argument('--model', type=Path, default=ROOT / 'data' / 'champion.pickle')
    args = parser.parse_args()
    build_site(args.output, args.model)
