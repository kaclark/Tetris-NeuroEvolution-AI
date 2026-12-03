"use strict";
const $ = (id) => document.getElementById(id);
if ("serviceWorker" in navigator && location.protocol !== "file:") {
  const updating = Boolean(navigator.serviceWorker.controller);
  if (updating) navigator.serviceWorker.addEventListener("controllerchange", () => location.reload(), { once: true });
  navigator.serviceWorker.register("./sw.js?v=BUILD_VERSION").catch(() => {});
}
const worker = new Worker("./worker.js?v=BUILD_VERSION", { type: "module" });
const palette = ["#000000", "#ae74f7", "#72e6ae", "#f87588", "#74a8fc", "#ffac70", "#f7da68", "#69d7e8"];
const names = ["T", "S", "Z", "J", "L", "I", "O"];
let state = null;
let requestId = 0;
let ready = false;
const pending = new Map();

function request(command) {
  return new Promise((resolve, reject) => {
    const id = ++requestId;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, command });
  });
}

function drawBoard(id, board) {
  const canvas = $(id);
  const ctx = canvas.getContext("2d");
  const cell = 30;
  ctx.fillStyle = "#0b1628";
  ctx.fillRect(0, 0, 300, 720);
  for (let y = 0; y < 24; y++) {
    for (let x = 0; x < 10; x++) {
      ctx.strokeStyle = "#1b2a40";
      ctx.strokeRect(x * cell + .5, y * cell + .5, cell, cell);
      const value = board?.cells[y][x] || 0;
      if (value) block(ctx, x, y, value);
    }
  }
  if (board && !board.over) {
    let ghost = board.y;
    const occupied = (x, y) => x < 0 || x >= 10 || y >= 24 || y >= 0 && board.cells[y][x];
    const collision = (y) => board.shape.some((row, cy) => row.some((value, cx) => value && occupied(board.x + cx, y + cy)));
    while (!collision(ghost + 1)) ghost++;
    board.shape.forEach((row, cy) => row.forEach((value, cx) => {
      if (value) {
        if (ghost !== board.y) {
          ctx.fillStyle = palette[value] + "35";
          ctx.fillRect((board.x + cx) * cell + 2, (ghost + cy) * cell + 2, cell - 4, cell - 4);
        }
        block(ctx, board.x + cx, board.y + cy, value);
      }
    }));
  }
}
function block(ctx, x, y, value) {
  const px = x * 30, py = y * 30;
  ctx.fillStyle = palette[value];
  ctx.fillRect(px + 1, py + 1, 28, 28);
  ctx.fillStyle = "#ffffff40";
  ctx.fillRect(px + 3, py + 3, 24, 4);
  ctx.fillStyle = "#07101e40";
  ctx.fillRect(px + 3, py + 25, 24, 3);
}
function drawNextPiece(board) {
  const canvas = $("human-next");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!board) {
    canvas.setAttribute("aria-label", "Next piece preview");
    return;
  }
  const filled = [];
  board.next_shape.forEach((row, y) => row.forEach((value, x) => {
    if (value) filled.push({ x, y, value });
  }));
  const minX = Math.min(...filled.map((cell) => cell.x));
  const minY = Math.min(...filled.map((cell) => cell.y));
  const width = Math.max(...filled.map((cell) => cell.x)) - minX + 1;
  const height = Math.max(...filled.map((cell) => cell.y)) - minY + 1;
  const size = Math.floor(Math.min(22, 88 / width, 88 / height));
  const left = (canvas.width - width * size) / 2;
  const top = (canvas.height - height * size) / 2;
  for (const { x, y, value } of filled) {
    const px = left + (x - minX) * size;
    const py = top + (y - minY) * size;
    ctx.fillStyle = palette[value];
    ctx.fillRect(px + 1, py + 1, size - 2, size - 2);
    ctx.fillStyle = "#ffffff40";
    ctx.fillRect(px + 3, py + 3, size - 6, 3);
  }
  canvas.setAttribute("aria-label", "Next piece: " + names[board.next]);
}
function render(next) {
  state = next;
  for (const [side, board] of [["human", state.human], ["ai", state.ai]]) {
    drawBoard(`${side}-board`, board);
    $(`${side}-score`).textContent = board?.score ?? 0;
    $(`${side}-pieces`).textContent = board?.placed ?? 0;
    $(`${side}-badge`).textContent = board?.done ? "Finished" : state.paused ? "Paused" : state.started ? "Playing" : "Ready";
    const overlay = $(`${side}-overlay`);
    overlay.hidden = state.started && !board.done && !state.paused;
    overlay.textContent = !state.started ? side === "human" ? "Press Start match" : "Waiting to start" : state.paused ? "Paused" : board.done ? board.over ? "Game over" : "Run complete" : "";
  }
  drawNextPiece(state.human);
  $("seed").textContent = state.started ? `Seed ${state.seed} · same pieces` : "Equal piece sequence";
  $("lead").textContent = !state.started ? "Ready to play" : state.finished ? state.lead > 0 ? "You win!" : state.lead < 0 ? "NEAT wins" : "It's a tie" : state.lead > 0 ? `You lead by ${state.lead}` : state.lead < 0 ? `NEAT leads by ${-state.lead}` : "Scores tied";
  $("new-game").textContent = state.started ? "New match" : "Start match";
  $("pause").disabled = !state.started || state.finished;
  $("pause").classList.toggle("paused", state.paused);
  $("pause").setAttribute("aria-label", state.paused ? "Resume match" : "Pause match");
  $("pause").title = state.paused ? "Resume match" : "Pause match";
  $("status").textContent = state.finished ? "Match complete" : state.paused ? "Match paused" : state.started ? "Match in progress" : "Ready to play";
}
function error(message) { $("error").hidden = false; $("error").textContent = message; }
worker.onmessage = ({ data }) => {
  if (data.type === "loading") $("status").textContent = data.message;
  if (data.type === "ready") { ready = true; $("new-game").disabled = false; render(data.state); }
  if (data.type === "state") render(data.state);
  if (data.type === "fatal") { error(data.error); $("status").textContent = "Unable to load"; }
  if (data.type === "response") {
    const task = pending.get(data.id);
    if (!task) return;
    pending.delete(data.id);
    if (data.error) task.reject(new Error(data.error));
    else { render(data.state); task.resolve(data.state); }
  }
};
function send(command) { request(command).catch((cause) => error(cause.message)); }
let downHeld = false;
function setSoftDrop(active) {
  if (downHeld === active) return;
  downHeld = active;
  document.querySelector(".pad-down").classList.toggle("pressed", active);
  send({ command: "soft_drop", active });
}
$("new-game").onclick = () => {
  downHeld = false;
  document.querySelector(".pad-down").classList.remove("pressed");
  if (ready) send({ command: "start", speed: Number($("speed").value) });
};
$("pause").onclick = () => { setSoftDrop(false); send({ command: "pause" }); };
function closeSettings() {
  $("settings-menu").hidden = true;
  $("settings-toggle").setAttribute("aria-expanded", "false");
}
$("settings-toggle").onclick = () => {
  const open = $("settings-menu").hidden;
  $("settings-menu").hidden = !open;
  $("settings-toggle").setAttribute("aria-expanded", String(open));
};
document.addEventListener("pointerdown", (event) => {
  if (!$("settings-menu").hidden && !event.target.closest(".settings")) closeSettings();
});
$("speed").onchange = () => {
  if (state?.started) send({ command: "state", speed: Number($("speed").value) });
  closeSettings();
};
const keyMoves = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "rotate_left", " ": "rotate_left", Enter: "hard_drop" };
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("settings-menu").hidden) { closeSettings(); return; }
  if (event.target instanceof HTMLSelectElement) return;
  if (event.key === "ArrowDown") {
    event.preventDefault();
    if (state?.started && !state.paused && !state.human.done) setSoftDrop(true);
  } else if (keyMoves[event.key]) {
    event.preventDefault();
    if (event.repeat && [" ", "ArrowUp", "Enter"].includes(event.key)) return;
    if (state?.started && !state.paused && !state.human.done) send({ command: "move", move: keyMoves[event.key] });
  } else if (event.key.toLowerCase() === "p" && state?.started && !state.finished) { setSoftDrop(false); send({ command: "pause" }); }
});
document.addEventListener("keyup", (event) => {
  if (event.key === "ArrowDown") { event.preventDefault(); setSoftDrop(false); }
});
window.addEventListener("blur", () => setSoftDrop(false));
document.querySelectorAll("[data-move]").forEach((button) => {
  button.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    if (!state?.started || state.paused || state.human.done) return;
    if (button.dataset.move === "down") {
      button.setPointerCapture(event.pointerId);
      setSoftDrop(true);
    } else {
      send({ command: "move", move: button.dataset.move });
    }
  });
  if (button.dataset.move === "down") {
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"])
      button.addEventListener(name, () => setSoftDrop(false));
  }
});
drawBoard("human-board", null);
drawBoard("ai-board", null);
