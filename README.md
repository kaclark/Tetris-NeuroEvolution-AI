# Tetris vs NEAT

Play Tetris side by side against a trained NEAT placement model. Both boards receive the **same seeded piece sequence**. Clear more lines during an **80-piece match** to win; a board also finishes if it tops out. The live scoreboard shows the lead and final result.

## Play in your browser

```bash
docker compose up -d --build
```

Open **http://localhost:8282/**. The boards fill the available screen height. Each board shows its score in its top frame, and the human board shows an image of the next piece; match status and Start sit with the controls. On wide screens, controls appear beside the boards. Use **← / →** to move, **Space** (or **↑**) to rotate counterclockwise in place, hold **↓** to make the piece fall faster, **Enter** to hard drop, and **P** to pause. On phones, Up and the center Rotate button rotate counterclockwise, holding Down speeds the fall, and Drop places the piece immediately. Use the gear icon to choose gravity speed and the pause icon to pause or resume a match.

The browser runs Python game rules and the trained `neat-python` network in a Pyodide worker, following Poker-AI's browser method. Docker exports the trusted `data/champion.pickle` to JSON during the build; the browser never receives the pickle. The first load downloads Pyodide. The installable progressive web app then caches the runtime, model, and game files for offline play. Use **Install app** or **Add to Home Screen** in your browser. Installation and offline play require localhost or HTTPS.

## Model quality

The champion is a NEAT network that scores every legal landing position using six board features: cleared lines, aggregate height, holes, bumpiness, maximum height, and well depth. It trains on shared seeded games, with a separate validation set used to select the saved network. The browser uses that same placement evaluator and game board. The original `data/legend.pickle` action-by-action model remains available for comparison.

On **50 held-out seeds (9001–9050), 80 pieces per game**:

| Model | Average cleared lines | Reached 80 pieces |
| --- | ---: | ---: |
| New NEAT placement model | 29.46 | 50/50 |
| Original model | 0.18 | 0/50 |

The training run used 20 generations, 40 genomes, two 200-piece training games per genome, and seed 42. This is a seeded benchmark against the original model, not a guarantee of performance on every piece sequence.

## Train and evaluate

```bash
uv run --with neat-python==1.1.0 python train.py train --generations 20 --games 2 --population 40 --workers 4 --max-pieces 200
uv run --with neat-python==1.1.0 python train.py evaluate --model data/champion.pickle --games 50 --max-pieces 80 --seed 9001
uv run --with neat-python==1.1.0 python -m unittest -v test_tetris_game.py
```

Training starts the NEAT population around a working placement heuristic, then evolves and selects a network on fixed validation games. To build locally with any trusted saved model:

```bash
uv run --with neat-python==1.1.0 python web.py --model data/champion.pickle
python3 -m http.server 8282 --directory dist
```

The build also accepts the original 283-input, five-output model. The `dist/` directory can be served by any static HTTP server. The original `run.py` and `tetris.py` remain as references for legacy desktop play and require Arcade and scientific Python dependencies.
