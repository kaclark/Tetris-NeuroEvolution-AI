import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

let python;
let timer;
let speed = 180;
let game;

async function fetchFile(path, binary = false) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error(`Cannot load ${path} (${response.status})`);
  return binary ? new Uint8Array(await response.arrayBuffer()) : response.text();
}

function execute(command) {
  python.globals.set("request_json", JSON.stringify(command));
  return JSON.parse(python.runPython("game.command(request_json)")).state;
}

function schedule(state) {
  clearTimeout(timer);
  if (state.started && !state.paused && !state.finished) {
    timer = setTimeout(() => {
      try {
        const next = execute({ command: "step" });
        self.postMessage({ type: "state", state: next });
        schedule(next);
      } catch (error) {
        self.postMessage({ type: "fatal", error: error.message });
      }
    }, speed);
  }
}

const ready = (async () => {
  self.postMessage({ type: "loading", message: "Loading Python runtime…" });
  python = await loadPyodide();
  self.postMessage({ type: "loading", message: "Loading trained NEAT model…" });
  python.FS.mkdirTree("/tetris");
  await Promise.all(["model_io.py", "tetris_game.py", "placement.py", "neat.zip"].map(async (name) => {
    python.FS.writeFile(`/tetris/${name}`, await fetchFile(`runtime/${name}`, name.endsWith(".zip")));
  }));
  const model = JSON.parse(await fetchFile("runtime/model.json"));
  python.globals.set("model_json", JSON.stringify(model));
  python.runPython(`
import json, sys
sys.path[:0] = ["/tetris", "/tetris/neat.zip"]
from tetris_game import Match
game = Match(json.loads(model_json))
game.network.activate([0] * len(game.network.input_nodes))
`);
  self.postMessage({ type: "ready", state: execute({ command: "state" }) });
})().catch((error) => {
  self.postMessage({ type: "fatal", error: `Could not load the game: ${error.message}` });
  throw error;
});

self.onmessage = async ({ data: { id, command } }) => {
  try {
    await ready;
    if (command.speed) speed = command.speed;
    const state = execute(command);
    self.postMessage({ type: "response", id, state });
    if (command.command !== "move" && command.command !== "soft_drop") schedule(state);
  } catch (error) {
    self.postMessage({ type: "response", id, error: error.message });
  }
};
