"""Standalone FastAPI + WebSocket server for the final CoinRun Pure Neural World Model demo."""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from functools import lru_cache
import io
from pathlib import Path
import struct
from threading import Lock
import time
from urllib.parse import urlparse
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
import torch
import uvicorn

from .model import (
    ACTION_COUNT,
    DEFAULT_NUM_STEPS,
    DEFAULT_SIGMA_CTX,
    DIFFICULTIES,
    FIT_MODES,
    FRAME_SHAPE,
    WorldModelSimulator,
    load_student_model,
    prepare_image_rgb,
    select_device,
)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = PACKAGE_ROOT / 'weights' / 'model.pt'
DEFAULT_LEVELS = PACKAGE_ROOT / 'assets' / 'levels.npz'
SAMPLE_MAPS_DIR = PACKAGE_ROOT / 'assets' / 'sample_maps'

BRANCH_LABELS = (
    'Quedarse quieto',
    'Mover a la izquierda',
    'Mover a la derecha',
    'Saltar y avanzar',
)
SAMPLE_LABELS = {
    'mapa_neon.png': 'Mapa Neón',
    'mapa_volcan.png': 'Mapa Volcán',
}
IMAGE_BYTES = 64 * 64 * 3
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_STORED_IMAGES = 32
LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1', '[::1]'}


class ActionInput(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    action: int = Field(ge=0, lt=ACTION_COUNT)


def _rgb_to_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode='RGB').save(buf, format='PNG')
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    return f'data:image/png;base64,{b64}'


def packet(frame: np.ndarray, step: int = 0, duration: float = 0.0) -> bytes:
    return struct.pack('<If', step, duration) + frame.tobytes()


class DemoServer:
    """Thread-safe inference state and asset manager for the final World Model."""

    def __init__(
        self,
        weights_path: Path,
        levels_path: Path | None,
        device: torch.device,
        num_steps: int = DEFAULT_NUM_STEPS,
        sigma_ctx: float = DEFAULT_SIGMA_CTX,
        fps: int = 15,
        initial_image: Path | None = None,
        initial_fit: str = 'cover',
    ):
        if not Path(weights_path).is_file():
            raise FileNotFoundError(f'No se encontraron los pesos del modelo en: {weights_path}')
        if initial_fit not in FIT_MODES:
            raise ValueError(f'Modo de ajuste inválido: {initial_fit}')

        self.device = device
        self.num_steps = int(num_steps)
        self.sigma_ctx = float(sigma_ctx)
        self.fps = int(fps)
        self.lock = Lock()

        self.model, payload = load_student_model(Path(weights_path), device)
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.architecture = str(payload.get('architecture', 'apex_v2_distilled_2step_edm'))
        if device.type == 'cuda':
            self.device_name = torch.cuda.get_device_name(device)
        else:
            self.device_name = 'CPU'

        self.has_levels = False
        self.cases: dict[str, np.ndarray] = {name: np.empty((0,), dtype=np.int64) for name in DIFFICULTIES}
        self.frames = None
        self.actions = None
        self.levels = None
        self.branches = None
        self.targets = None
        self.valid = None

        if levels_path is not None and Path(levels_path).is_file():
            with np.load(Path(levels_path), allow_pickle=False) as archive:
                self.frames = archive['context']
                self.actions = archive['context_actions']
                self.levels = archive['levels']
                self.branches = archive['branches']
                self.targets = archive['targets']
                self.valid = archive['valid']
                modes = archive['modes']
            for mode, name in enumerate(DIFFICULTIES):
                available = np.flatnonzero(modes == mode)
                lengths = self.valid[available].sum(axis=2)
                preferred = available[np.minimum(lengths[:, 2], lengths[:, 3]) >= 16]
                self.cases[name] = (preferred if len(preferred) else available)[:6]
            self.has_levels = True
            first = int(self.cases['easy'][0]) if len(self.cases['easy']) else 0
            self._make_sim(0).warmup(self.frames[first], self.actions[first], count=2)
        else:
            dummy_frames = np.zeros((self.model.CTX_LEN, *FRAME_SHAPE), dtype=np.uint8)
            dummy_acts = np.full((self.model.CTX_LEN - 1,), 4, dtype=np.int64)
            self._make_sim(0).warmup(dummy_frames, dummy_acts, count=1)

        self.sample_maps: dict[str, tuple[Path, str]] = {}
        if SAMPLE_MAPS_DIR.is_dir():
            for file_path in sorted(SAMPLE_MAPS_DIR.glob('*.png')):
                label = SAMPLE_LABELS.get(file_path.name, file_path.stem.replace('_', ' ').title())
                self.sample_maps[file_path.name] = (file_path, label)

        self._image_store: OrderedDict[str, dict] = OrderedDict()
        self._pinned_image_id: str | None = None
        self.initial_image_meta: dict | None = None
        if initial_image is not None:
            rgb = prepare_image_rgb(Path(initial_image), fit=initial_fit)
            meta = self.register_image(rgb, Path(initial_image).name, initial_fit, pinned=True)
            self._pinned_image_id = meta['image_id']
            self.initial_image_meta = meta

    def _make_sim(self, mode: int) -> WorldModelSimulator:
        return WorldModelSimulator(
            self.model,
            self.device,
            mode=mode,
            num_steps=self.num_steps,
            sigma_ctx=self.sigma_ctx,
            order=1,
            amp=True,
        )

    def register_image(self, rgb: np.ndarray, name: str, fit: str, pinned: bool = False) -> dict:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.shape != FRAME_SHAPE:
            raise ValueError(f'Forma de imagen inválida: {arr.shape}')
        image_id = uuid.uuid4().hex[:16]
        preview = _rgb_to_data_url(arr)
        entry = {
            'image_id': image_id,
            'name': name,
            'fit': fit,
            'rgb': arr,
            'preview': preview,
            'pinned': pinned,
        }
        with self.lock:
            self._image_store[image_id] = entry
            while len(self._image_store) > MAX_STORED_IMAGES:
                oldest_key = next(iter(self._image_store))
                if oldest_key == self._pinned_image_id and len(self._image_store) > 1:
                    self._image_store.move_to_end(oldest_key)
                    oldest_key = next(iter(self._image_store))
                if oldest_key == self._pinned_image_id:
                    break
                self._image_store.pop(oldest_key, None)
        return {
            'image_id': image_id,
            'name': name,
            'fit': fit,
            'preview': preview,
        }

    def get_image_rgb(self, image_id: str) -> np.ndarray:
        with self.lock:
            entry = self._image_store.get(image_id)
            if entry is None:
                raise HTTPException(404, 'Imagen no encontrada o expirada; vuelve a cargarla.')
            return entry['rgb']

    def identify(self, difficulty: str, case: int) -> tuple[int, int]:
        if not self.has_levels:
            raise HTTPException(404, 'No hay niveles de referencia cargados.')
        if difficulty not in self.cases or not 0 <= case < len(self.cases[difficulty]):
            raise HTTPException(404, 'Nivel inexistente.')
        return int(self.cases[difficulty][case]), DIFFICULTIES.index(difficulty)

    def list_cases(self) -> dict[str, list[int]]:
        if not self.has_levels:
            return {name: [] for name in DIFFICULTIES}
        return {name: [int(self.levels[i]) for i in indices] for name, indices in self.cases.items()}

    def start_level(self, index: int, mode: int) -> tuple[WorldModelSimulator, np.ndarray]:
        sim = self._make_sim(mode)
        with self.lock:
            initial = sim.reset(self.frames[index], self.actions[index])
        return sim, initial

    def start_from_rgb(self, rgb: np.ndarray, mode: int) -> tuple[WorldModelSimulator, np.ndarray]:
        sim = self._make_sim(mode)
        with self.lock:
            initial = sim.reset_from_image(rgb)
        return sim, initial

    def step(self, sim: WorldModelSimulator, action: int) -> tuple[np.ndarray, float]:
        with self.lock:
            t0 = time.perf_counter()
            frame = sim.advance(action)
            ms = (time.perf_counter() - t0) * 1000.0
        return frame, ms

    @lru_cache(maxsize=24)
    def comparison(self, difficulty: str, case: int, branch: int) -> np.ndarray:
        index, mode = self.identify(difficulty, case)
        if not 0 <= branch < len(BRANCH_LABELS):
            raise HTTPException(404, 'Rama inexistente.')
        horizon = int(self.valid[index, branch].sum())
        frames = self.frames[index]
        targets = self.targets[index, branch, :horizon]
        real_seq = np.concatenate((frames[-1:], targets), axis=0)

        sim, initial = self.start_level(index, mode)
        pred_seq = np.empty((horizon + 1, *FRAME_SHAPE), dtype=np.uint8)
        pred_seq[0] = initial
        for i, cmd in enumerate(self.branches[branch, :horizon], 1):
            pred_seq[i], _ = self.step(sim, int(cmd))
        return np.stack((real_seq, pred_seq), axis=1)


HTML_PAGE = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>CoinRun — Pure Neural World Model (Final)</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #070b14;
    --panel: #0f172a;
    --panel-2: #111c34;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #2563eb;
    --ok: #22c55e;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: radial-gradient(circle at top, #0f172a 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 20px 18px 36px; }
  header {
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 14px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 22px; letter-spacing: -0.01em; color: #f8fafc; }
  .sub { font-size: 13px; color: var(--muted); margin-top: 4px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
    background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .tabs { display: flex; gap: 8px; }
  button, select {
    background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    border-radius: 9px; padding: 8px 13px; font-size: 13px; cursor: pointer;
    transition: background 0.15s, border-color 0.15s, transform 0.05s;
  }
  button:hover:not(:disabled) { background: #273549; border-color: #475569; }
  button:active:not(:disabled) { transform: translateY(1px); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.active { background: var(--accent-2); border-color: #3b82f6; font-weight: 600; }
  button.primary { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
  button.primary:hover:not(:disabled) { background: #0369a1; }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 16px; box-shadow: 0 14px 36px rgba(0,0,0,0.35);
  }
  .source-bar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding-bottom: 14px; margin-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }
  .toolbar label { font-size: 13px; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; }
  .image-panel {
    display: grid; grid-template-columns: 1fr auto; gap: 14px; align-items: center;
    background: var(--panel-2); border: 1px solid #1e3a5f; border-radius: 12px;
    padding: 12px 14px; margin-bottom: 16px;
  }
  @media (max-width: 720px) { .image-panel { grid-template-columns: 1fr; } }
  .dropzone {
    border: 1.5px dashed #38bdf8; border-radius: 10px; padding: 12px 14px;
    background: rgba(15, 23, 42, 0.7); transition: background 0.15s, border-color 0.15s;
  }
  .dropzone.dragover { background: rgba(56, 189, 248, 0.16); border-color: #7dd3fc; }
  .drop-title { font-size: 13.5px; font-weight: 600; color: #f8fafc; margin-bottom: 6px; }
  .drop-hint { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
  .drop-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .preview-box {
    display: flex; flex-direction: column; align-items: center; gap: 6px;
    min-width: 112px;
  }
  .preview-img {
    width: 96px; height: 96px; image-rendering: pixelated;
    border-radius: 8px; border: 2px solid #334155; background: #020617; object-fit: cover;
  }
  .preview-cap { font-size: 11.5px; color: var(--muted); max-width: 130px; text-align: center; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .stage { display: flex; flex-wrap: wrap; gap: 22px; justify-content: center; margin: 12px 0; }
  .screen-box { text-align: center; }
  .screen-label { font-size: 13px; font-weight: 600; margin-bottom: 8px; color: var(--accent); }
  canvas {
    width: 384px; height: 384px; max-width: 100%; aspect-ratio: 1 / 1;
    image-rendering: pixelated; border-radius: 12px; border: 2px solid #334155;
    background: #000; outline: none;
  }
  canvas:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.25); }
  .stats {
    display: flex; flex-wrap: wrap; gap: 18px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; background: #020617; border: 1px solid #1e293b;
    padding: 10px 14px; border-radius: 10px; margin-top: 12px;
  }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
  .hold-btn.pressed { background: #2563eb; border-color: #60a5fa; }
  .status-msg { font-size: 12px; color: #bae6fd; margin-top: 6px; min-height: 16px; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>CoinRun — Pure Neural World Model</h1>
      <div class="sub">
        <span>Versión Final: JEPA-DiT Student (2 pasos Euler · sin atlas RGB)</span>
        <span class="badge" id="hw-badge">Cargando…</span>
      </div>
    </div>
    <div class="tabs">
      <button id="tab-play" class="active">Jugar</button>
      <button id="tab-cmp">Comparar vs Procgen</button>
    </div>
  </header>

  <div id="view-play" class="card">
    <div class="source-bar">
      <span style="font-size:13px;color:var(--muted);font-weight:600;">Origen del mapa:</span>
      <button id="src-preset" class="active">Niveles incluidos</button>
      <button id="src-image">Imagen personalizada (Nuevo mapa)</button>
      <span style="flex:1"></span>
      <button id="btn-save-frame" title="Descargar imagen actual 64x64 en PNG">Guardar cuadro (PNG)</button>
    </div>

    <div id="panel-image" class="image-panel hidden">
      <div id="dropzone" class="dropzone">
        <div class="drop-title">Cargar cualquier imagen para jugar un mapa nuevo</div>
        <div class="drop-hint">Arrastra una imagen aquí, selecciona un archivo (PNG/JPG/WebP/BMP) o pega desde el portapapeles con <strong>Ctrl+V</strong>.</div>
        <div class="drop-actions">
          <input id="file-input" type="file" accept="image/*" class="hidden" />
          <button id="btn-choose-file" class="primary" type="button">Elegir imagen…</button>
          <label style="font-size:12.5px;color:var(--muted);display:inline-flex;align-items:center;gap:6px;">
            Ajuste:
            <select id="fit-select">
              <option value="cover">Recorte cuadrado</option>
              <option value="stretch">Ajustar completo</option>
              <option value="pixel">Pixel-art exacto</option>
            </select>
          </label>
          <span id="sample-buttons" style="display:inline-flex;gap:6px;flex-wrap:wrap;"></span>
        </div>
        <div class="status-msg" id="image-status"></div>
      </div>
      <div class="preview-box">
        <img id="img-preview" class="preview-img" alt="Vista previa 64x64" />
        <div id="img-caption" class="preview-cap">Sin imagen</div>
      </div>
    </div>

    <div class="toolbar">
      <label>Dificultad
        <select id="play-diff">
          <option value="easy">Fácil (easy)</option>
          <option value="hard">Difícil (hard)</option>
        </select>
      </label>
      <label id="wrap-play-case">Nivel
        <select id="play-case"></select>
      </label>
      <button id="btn-start" class="primary">Empezar / Pausar (P)</button>
      <button id="btn-reset">Reiniciar (R)</button>
      <button id="btn-next">Otro nivel (N)</button>
    </div>

    <div class="stage">
      <div class="screen-box">
        <div class="screen-label" id="lbl-0">World Model (64×64)</div>
        <canvas id="cv-0" width="64" height="64" tabindex="0"></canvas>
      </div>
    </div>

    <div class="stats">
      <span>Estado: <strong id="st-state">Listo</strong></span>
      <span>Mapa: <strong id="st-map">—</strong></span>
      <span>Paso: <strong id="st-step">0</strong></span>
      <span>Ritmo: <strong id="st-fps">0</strong> FPS</span>
      <span>Inferencia: <strong id="st-ms">0</strong> ms</span>
    </div>

    <div class="controls">
      <span style="font-size:12px;color:var(--muted);">Controles (← → ↑ ↓ Espacio) o clic:</span>
      <button data-act="1" class="hold-btn">← Izquierda</button>
      <button data-act="2" class="hold-btn">↖ Izq + Saltar</button>
      <button data-act="5" class="hold-btn">↑ Saltar</button>
      <button data-act="7" class="hold-btn">→ Derecha</button>
      <button data-act="8" class="hold-btn">↗ Der + Saltar</button>
      <button data-act="4" class="hold-btn">● Quieto</button>
    </div>
  </div>

  <div id="view-cmp" class="card hidden">
    <div class="toolbar">
      <label>Dificultad
        <select id="cmp-diff">
          <option value="easy">easy</option>
          <option value="hard">hard</option>
        </select>
      </label>
      <label>Nivel <select id="cmp-case"></select></label>
      <label>Rama <select id="cmp-branch"></select></label>
      <button id="btn-cmp" class="primary">Reproducir</button>
    </div>
    <div class="stage">
      <div class="screen-box">
        <div class="screen-label" style="color:var(--ok);">Procgen real</div>
        <canvas id="cv-real" width="64" height="64"></canvas>
      </div>
      <div class="screen-box">
        <div class="screen-label">World Model (Final)</div>
        <canvas id="cv-pred" width="64" height="64"></canvas>
      </div>
    </div>
    <div class="stats"><span id="cmp-info">Listo</span></div>
  </div>
</div>

<script>
(() => {
  const byId = id => document.getElementById(id);
  const frameBytes = 64 * 64 * 3;
  const headerBytes = 8;

  let cfg = null;
  let sourceMode = 'preset';
  let activeImage = null;
  let lastRawFile = null;
  let socket = null;
  let running = false;
  let waiting = false;
  let timer = null;
  let cmpTimer = null;
  let frameTimes = [];
  const held = new Set();
  let buttonAction = null;

  function makePainter(cv) {
    const ctx = cv.getContext('2d', { alpha: false });
    const img = ctx.createImageData(64, 64);
    return bytes => {
      for (let s = 0, d = 0; s < bytes.length; s += 3, d += 4) {
        img.data[d] = bytes[s];
        img.data[d + 1] = bytes[s + 1];
        img.data[d + 2] = bytes[s + 2];
        img.data[d + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    };
  }

  const paint0 = makePainter(byId('cv-0'));
  const paintReal = makePainter(byId('cv-real'));
  const paintPred = makePainter(byId('cv-pred'));

  function currentAction() {
    if (buttonAction !== null) return buttonAction;
    const dx = (held.has('ArrowRight') ? 1 : 0) - (held.has('ArrowLeft') ? 1 : 0);
    const dy = (held.has('ArrowUp') || held.has('Space') ? 1 : 0) - (held.has('ArrowDown') ? 1 : 0);
    return (dx + 1) * 3 + dy + 1;
  }

  function populateCases(sel, diff) {
    sel.innerHTML = '';
    const list = (cfg && cfg.levels && cfg.levels[diff]) ? cfg.levels[diff] : [];
    list.forEach((lvl, i) => {
      const o = document.createElement('option');
      o.value = String(i);
      o.textContent = String(lvl);
      sel.appendChild(o);
    });
  }

  function stopLoop(statusText = 'Pausado') {
    running = false;
    if (timer) { clearInterval(timer); timer = null; }
    byId('st-state').textContent = statusText;
  }

  function startLoop() {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    if (timer) clearInterval(timer);
    running = true;
    byId('st-state').textContent = 'En juego';
    timer = setInterval(() => {
      if (!running || waiting || !socket || socket.readyState !== WebSocket.OPEN) return;
      waiting = true;
      socket.send(JSON.stringify({ action: currentAction() }));
    }, 1000 / (cfg ? cfg.fps : 15));
  }

  function togglePause() {
    if (running) stopLoop('Pausado');
    else startLoop();
  }

  function setSourceMode(mode) {
    sourceMode = mode;
    const isImage = mode === 'image';
    byId('src-preset').classList.toggle('active', !isImage);
    byId('src-image').classList.toggle('active', isImage);
    byId('panel-image').classList.toggle('hidden', !isImage);
    byId('wrap-play-case').classList.toggle('hidden', isImage);
    byId('btn-next').classList.toggle('hidden', isImage);
    if (!isImage) {
      connect();
    } else if (activeImage) {
      connect();
    } else {
      if (socket) { socket.close(); socket = null; }
      stopLoop('Sube o elige una imagen');
      byId('st-map').textContent = 'Sin imagen';
      byId('st-step').textContent = '0';
      byId('st-fps').textContent = '0';
    }
  }

  function connect() {
    if (socket) { socket.close(); socket = null; }
    stopLoop('Cargando…');
    waiting = false;
    frameTimes = [];

    const diff = byId('play-diff').value;
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    let url = '';

    if (sourceMode === 'image') {
      if (!activeImage) {
        byId('st-state').textContent = 'Sube o elige una imagen';
        return;
      }
      url = `${proto}//${location.host}/play-image/${encodeURIComponent(diff)}?image_id=${encodeURIComponent(activeImage.image_id)}`;
      byId('lbl-0').textContent = `Mapa personalizado: ${activeImage.name}`;
      byId('st-map').textContent = activeImage.name;
    } else {
      if (!cfg || !cfg.has_levels) {
        setSourceMode('image');
        return;
      }
      const kase = byId('play-case').value || '0';
      const lvlLabel = byId('play-case').selectedOptions[0]?.textContent || kase;
      url = `${proto}//${location.host}/play/${encodeURIComponent(diff)}/${encodeURIComponent(kase)}`;
      byId('lbl-0').textContent = `CoinRun (${diff} · nivel ${lvlLabel})`;
      byId('st-map').textContent = `${diff} #${lvlLabel}`;
    }

    socket = new WebSocket(url);
    socket.binaryType = 'arraybuffer';
    socket.onmessage = ev => {
      const buf = ev.data;
      if (buf.byteLength < headerBytes + frameBytes) return;
      const dv = new DataView(buf);
      const step = dv.getUint32(0, true);
      const ms = dv.getFloat32(4, true);
      paint0(new Uint8Array(buf, headerBytes, frameBytes));
      byId('st-step').textContent = String(step);
      byId('st-ms').textContent = step > 0 ? ms.toFixed(1) : '—';
      const now = performance.now();
      if (step > 0) {
        frameTimes.push(now);
        while (frameTimes.length > 20) frameTimes.shift();
        if (frameTimes.length >= 2) {
          const fps = (frameTimes.length - 1) * 1000 / (frameTimes[frameTimes.length - 1] - frameTimes[0]);
          byId('st-fps').textContent = fps.toFixed(1);
        }
      } else {
        byId('st-fps').textContent = '0';
        byId('st-state').textContent = 'Listo';
      }
      waiting = false;
    };
    socket.onclose = () => {
      stopLoop('Desconectado');
      waiting = false;
    };
  }

  function applyLoadedImage(data) {
    activeImage = data;
    byId('img-preview').src = data.preview;
    byId('img-caption').textContent = `${data.name} (${data.fit})`;
    byId('image-status').textContent = `Imagen lista (${data.name}) · 64×64 RGB`;
    setSourceMode('image');
    byId('cv-0').focus({ preventScroll: true });
  }

  async function uploadImageFile(file) {
    if (!file) return;
    lastRawFile = file;
    byId('image-status').textContent = 'Procesando imagen…';
    const form = new FormData();
    form.append('file', file, file.name || 'clipboard.png');
    form.append('fit', byId('fit-select').value);
    try {
      const res = await fetch('/api/image', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'No se pudo procesar la imagen.');
      applyLoadedImage(data);
    } catch (err) {
      byId('image-status').textContent = err.message || 'Error al subir la imagen.';
    }
  }

  async function loadSampleMap(filename) {
    lastRawFile = null;
    byId('image-status').textContent = 'Cargando mapa de ejemplo…';
    try {
      const res = await fetch(`/api/sample-image/${encodeURIComponent(filename)}`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Error al cargar mapa.');
      applyLoadedImage(data);
    } catch (err) {
      byId('image-status').textContent = err.message || 'Error al cargar mapa.';
    }
  }

  // Dropzone, file chooser & clipboard paste
  const dropzone = byId('dropzone');
  const fileInput = byId('file-input');
  byId('btn-choose-file').addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files[0]) uploadImageFile(fileInput.files[0]);
    fileInput.value = '';
  });
  dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', e => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadImageFile(e.dataTransfer.files[0]);
    }
  });
  document.addEventListener('paste', e => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type && item.type.startsWith('image/')) {
        const blob = item.getAsFile();
        if (blob) { uploadImageFile(blob); break; }
      }
    }
  });
  byId('fit-select').addEventListener('change', () => {
    if (lastRawFile) uploadImageFile(lastRawFile);
  });

  // Keyboard & button controls
  document.addEventListener('keydown', e => {
    if (byId('view-play').classList.contains('hidden')) return;
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
    if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Space'].includes(e.code)) {
      e.preventDefault();
      held.add(e.code);
      if (!running) startLoop();
    } else if (e.key.toLowerCase() === 'r') {
      connect();
    } else if (e.key.toLowerCase() === 'p') {
      togglePause();
    } else if (e.key.toLowerCase() === 'n' && sourceMode === 'preset') {
      const sel = byId('play-case');
      if (sel.options.length) {
        sel.value = String((Number(sel.value) + 1) % sel.options.length);
        connect();
      }
    }
  });
  document.addEventListener('keyup', e => { held.delete(e.code); });

  document.querySelectorAll('.hold-btn').forEach(btn => {
    const act = Number(btn.dataset.act);
    const pressBtn = () => {
      buttonAction = act;
      btn.classList.add('pressed');
      if (!running) startLoop();
    };
    const relBtn = () => {
      buttonAction = null;
      btn.classList.remove('pressed');
    };
    btn.addEventListener('mousedown', pressBtn);
    btn.addEventListener('mouseup', relBtn);
    btn.addEventListener('mouseleave', relBtn);
    btn.addEventListener('touchstart', e => { e.preventDefault(); pressBtn(); }, { passive: false });
    btn.addEventListener('touchend', relBtn);
  });

  byId('src-preset').addEventListener('click', () => setSourceMode('preset'));
  byId('src-image').addEventListener('click', () => setSourceMode('image'));
  byId('btn-start').addEventListener('click', togglePause);
  byId('btn-reset').addEventListener('click', connect);
  byId('btn-next').addEventListener('click', () => {
    const sel = byId('play-case');
    if (sel.options.length) {
      sel.value = String((Number(sel.value) + 1) % sel.options.length);
      connect();
    }
  });
  byId('play-diff').addEventListener('change', () => {
    if (sourceMode === 'preset') populateCases(byId('play-case'), byId('play-diff').value);
    connect();
  });
  byId('play-case').addEventListener('change', connect);
  byId('btn-save-frame').addEventListener('click', () => {
    const a = document.createElement('a');
    a.download = `coinrun_step_${byId('st-step').textContent}.png`;
    a.href = byId('cv-0').toDataURL('image/png');
    a.click();
  });

  async function runCompare() {
    if (cmpTimer) { clearInterval(cmpTimer); cmpTimer = null; }
    if (!cfg || !cfg.has_levels) return;
    const d = byId('cmp-diff').value;
    const c = byId('cmp-case').value;
    const b = byId('cmp-branch').value;
    byId('cmp-info').textContent = 'Generando comparación…';
    const res = await fetch(`/api/compare/${encodeURIComponent(d)}/${encodeURIComponent(c)}/${encodeURIComponent(b)}`);
    if (!res.ok) { byId('cmp-info').textContent = 'Error al comparar.'; return; }
    const total = Number(res.headers.get('X-Frames'));
    const buf = new Uint8Array(await res.arrayBuffer());
    let i = 0;
    const draw = () => {
      const off = i * 2 * frameBytes;
      paintReal(buf.subarray(off, off + frameBytes));
      paintPred(buf.subarray(off + frameBytes, off + 2 * frameBytes));
      byId('cmp-info').textContent = `Paso ${i} / ${total - 1}`;
      i = (i + 1) % total;
    };
    draw();
    cmpTimer = setInterval(draw, 100);
  }

  byId('tab-play').addEventListener('click', () => {
    byId('tab-play').classList.add('active');
    byId('tab-cmp').classList.remove('active');
    byId('view-play').classList.remove('hidden');
    byId('view-cmp').classList.add('hidden');
    if (cmpTimer) { clearInterval(cmpTimer); cmpTimer = null; }
  });
  byId('tab-cmp').addEventListener('click', () => {
    byId('tab-cmp').classList.add('active');
    byId('tab-play').classList.remove('active');
    byId('view-cmp').classList.remove('hidden');
    byId('view-play').classList.add('hidden');
    stopLoop('Pausado');
    runCompare();
  });
  byId('cmp-diff').addEventListener('change', () => populateCases(byId('cmp-case'), byId('cmp-diff').value));
  byId('btn-cmp').addEventListener('click', runCompare);

  fetch('/api/config').then(r => r.json()).then(data => {
    cfg = data;
    byId('hw-badge').textContent = `${cfg.device.toUpperCase()} (${cfg.device_name}) · ${(cfg.params / 1e6).toFixed(2)}M params`;
    if (!cfg.has_levels) {
      byId('src-preset').classList.add('hidden');
      byId('tab-cmp').classList.add('hidden');
    } else {
      populateCases(byId('play-case'), 'easy');
      populateCases(byId('cmp-case'), 'easy');
      cfg.branches.forEach((b, i) => {
        const o = document.createElement('option');
        o.value = String(i);
        o.textContent = b;
        if (i === 3) o.selected = true;
        byId('cmp-branch').appendChild(o);
      });
    }

    const sb = byId('sample-buttons');
    (cfg.sample_maps || []).forEach(item => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = `Probar: ${item.label}`;
      btn.addEventListener('click', () => loadSampleMap(item.file));
      sb.appendChild(btn);
    });

    if (cfg.initial_image) {
      applyLoadedImage(cfg.initial_image);
    } else if (cfg.has_levels) {
      setSourceMode('preset');
    } else {
      setSourceMode('image');
    }
  });
})();
</script>
</body>
</html>
"""


def _origin_matches_host(socket: WebSocket) -> bool:
    origin = socket.headers.get('origin')
    if not origin:
        return True
    host_header = socket.headers.get('host', '')
    host_name = urlparse(f'//{host_header}').hostname
    origin_host = urlparse(origin).hostname
    return bool(host_name and origin_host and host_name.lower() == origin_host.lower())


def create_app(demo: DemoServer, *, loopback_only: bool = True) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    if loopback_only:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost', '[::1]'])

    @app.get('/')
    def index():
        return HTMLResponse(HTML_PAGE)

    @app.get('/api/config')
    def config():
        return {
            'fps': demo.fps,
            'device': demo.device.type,
            'device_name': demo.device_name,
            'params': demo.param_count,
            'architecture': demo.architecture,
            'steps': demo.num_steps,
            'sigma_ctx': demo.sigma_ctx,
            'has_levels': demo.has_levels,
            'levels': demo.list_cases(),
            'branches': BRANCH_LABELS,
            'sample_maps': [
                {'file': fname, 'label': label}
                for fname, (_, label) in demo.sample_maps.items()
            ],
            'initial_image': demo.initial_image_meta,
        }

    @app.post('/api/image')
    async def upload_image(file: UploadFile = File(...), fit: str = Form('cover')):
        if fit not in FIT_MODES:
            raise HTTPException(400, f'Modo de ajuste inválido: {fit}')
        raw = await file.read()
        if not raw:
            raise HTTPException(400, 'El archivo está vacío.')
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'La imagen supera el límite de 15 MB.')
        try:
            rgb = await run_in_threadpool(prepare_image_rgb, raw, fit)
        except Exception as exc:
            raise HTTPException(400, f'No se pudo decodificar la imagen: {exc}') from exc
        return demo.register_image(rgb, file.filename or 'imagen.png', fit)

    @app.post('/api/sample-image/{name}')
    def load_sample(name: str, fit: str = 'cover'):
        if name not in demo.sample_maps:
            raise HTTPException(404, 'Mapa de ejemplo no encontrado.')
        if fit not in FIT_MODES:
            raise HTTPException(400, f'Modo de ajuste inválido: {fit}')
        path, _ = demo.sample_maps[name]
        rgb = prepare_image_rgb(path, fit=fit)
        return demo.register_image(rgb, name, fit)

    @app.get('/api/compare/{difficulty}/{case}/{branch}')
    def compare(difficulty: str, case: int, branch: int):
        frames = demo.comparison(difficulty, case, branch)
        return Response(
            frames.tobytes(),
            media_type='application/octet-stream',
            headers={'X-Frames': str(len(frames)), 'Cache-Control': 'no-store'},
        )

    async def _stream_sim(socket: WebSocket, sim: WorldModelSimulator, initial: np.ndarray):
        try:
            await socket.send_bytes(packet(initial))
            step = 0
            while True:
                cmd = ActionInput.model_validate_json(await socket.receive_text())
                frame, ms = await run_in_threadpool(demo.step, sim, cmd.action)
                step += 1
                await socket.send_bytes(packet(frame, step, ms))
        except WebSocketDisconnect:
            return
        except ValidationError:
            await socket.close(code=1008, reason='Acción inválida.')

    @app.websocket('/play/{difficulty}/{case}')
    async def play(socket: WebSocket, difficulty: str, case: int):
        if not _origin_matches_host(socket):
            await socket.close(code=1008)
            return
        try:
            index, mode = demo.identify(difficulty, case)
        except HTTPException:
            await socket.close(code=1008)
            return
        await socket.accept()
        sim, initial = await run_in_threadpool(demo.start_level, index, mode)
        await _stream_sim(socket, sim, initial)

    @app.websocket('/play-image/{difficulty}')
    async def play_image(socket: WebSocket, difficulty: str, image_id: str | None = None):
        if not _origin_matches_host(socket) or difficulty not in DIFFICULTIES:
            await socket.close(code=1008)
            return
        mode = DIFFICULTIES.index(difficulty)
        if image_id is not None:
            try:
                rgb = demo.get_image_rgb(image_id)
            except HTTPException:
                await socket.close(code=1008, reason='Imagen no encontrada.')
                return
            await socket.accept()
        else:
            await socket.accept()
            msg = await socket.receive()
            if msg['type'] == 'websocket.disconnect':
                return
            raw = msg.get('bytes')
            if raw is None or len(raw) != IMAGE_BYTES:
                await socket.close(code=1003, reason='Se requiere una imagen RGB de 64x64.')
                return
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(FRAME_SHAPE).copy()

        sim, initial = await run_in_threadpool(demo.start_from_rgb, rgb, mode)
        await _stream_sim(socket, sim, initial)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='Host de escucha (usa 0.0.0.0 para acceso remoto)')
    parser.add_argument('--port', type=int, default=8765, help='Puerto HTTP/WebSocket')
    parser.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'), help='Dispositivo de inferencia')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS, help='Ruta al checkpoint final (.pt)')
    parser.add_argument('--levels', type=Path, default=DEFAULT_LEVELS, help='Niveles de referencia (.npz)')
    parser.add_argument('--image', type=Path, default=None, help='Imagen inicial para jugar un mapa nuevo al abrir')
    parser.add_argument('--fit', default='cover', choices=FIT_MODES, help='Ajuste al convertir --image a 64x64')
    parser.add_argument('--sigma-ctx', type=float, default=DEFAULT_SIGMA_CTX)
    parser.add_argument('--steps', type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument('--fps', type=int, default=15)
    args = parser.parse_args()

    device = select_device(args.device)
    levels_path = args.levels if args.levels is not None and args.levels.is_file() else None
    demo = DemoServer(
        weights_path=args.weights,
        levels_path=levels_path,
        device=device,
        num_steps=args.steps,
        sigma_ctx=args.sigma_ctx,
        fps=args.fps,
        initial_image=args.image,
        initial_fit=args.fit,
    )
    loopback_only = args.host in LOOPBACK_HOSTS
    print(f'[CoinRun Demo] Modelo listo en {device} ({demo.device_name}) | http://{args.host}:{args.port}')
    uvicorn.run(
        create_app(demo, loopback_only=loopback_only),
        host=args.host,
        port=args.port,
        ws_max_size=65536,
        access_log=False,
    )


if __name__ == '__main__':
    main()
