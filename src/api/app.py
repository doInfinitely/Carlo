"""FastAPI dashboard with live-updating Elo charts, leaderboard, and tree stats via SSE."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
from typing import Any, Dict, List, Optional

try:
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse
    from sse_starlette.sse import EventSourceResponse

    _HAS_DEPS = True
except ImportError:
    _HAS_DEPS = False


# ---------------------------------------------------------------------------
# Thread-safe dashboard state with SSE subscriber system
# ---------------------------------------------------------------------------


class DashboardState:
    """Thread-safe state store with asyncio.Queue-based SSE fanout."""

    def __init__(self) -> None:
        self._state: Dict[str, Any] = {
            "status": "idle",
            "iteration": 0,
            "total_iterations": 0,
            "tree_size": 0,
            "total_games": 0,
            "elapsed": 0.0,
            "best_elo": None,
            "best_variant_id": None,
            "leaderboard": [],
            "elo_trajectories": {},
            "elo_distribution": [],
            "tree_depth_histogram": [],
            "last_eval_summary": None,
        }
        self._lock = threading.Lock()
        self._subscribers: List[asyncio.Queue] = []
        self._sub_lock = threading.Lock()
        self._games: List[Dict[str, Any]] = []
        self._games_lock = threading.Lock()

    def push_update(self, data: Dict[str, Any]) -> None:
        """Called from the sync MCTS thread to update state and notify SSE clients."""
        with self._lock:
            self._state.update(data)
            snapshot = copy.deepcopy(self._state)

        payload = json.dumps(snapshot, default=str)
        with self._sub_lock:
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    # Drop oldest if full, then add new
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    try:
                        q.put_nowait(payload)
                    except asyncio.QueueFull:
                        pass

    def subscribe(self) -> asyncio.Queue:
        """Create a new per-client SSE queue."""
        q: asyncio.Queue = asyncio.Queue(maxsize=50)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        """Remove a client queue."""
        with self._sub_lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def get_snapshot(self) -> Dict[str, Any]:
        """Thread-safe copy for polling fallback."""
        with self._lock:
            return copy.deepcopy(self._state)

    # --- Tunable parameters (read by MCTS thread, written by API) ----------

    _TUNABLE_DEFAULTS = {
        "ucb_c": 1.25,
        "vl_n": 1.0,
        "vl_w": 1.0,
    }

    _TUNABLE_RANGES = {
        "ucb_c": (0.0, 10.0),
        "vl_n": (0.0, 5.0),
        "vl_w": (0.0, 5.0),
    }

    def _init_tunable(self) -> None:
        if not hasattr(self, "_tunable"):
            self._tunable: Dict[str, float] = dict(self._TUNABLE_DEFAULTS)
            self._tunable_lock = threading.Lock()
            self._tunable_log: List[Dict[str, Any]] = []

    def get_tunable(self) -> Dict[str, float]:
        """Read current tunable parameters (called from MCTS thread)."""
        self._init_tunable()
        with self._tunable_lock:
            return dict(self._tunable)

    def set_tunable(self, params: Dict[str, float]) -> Dict[str, float]:
        """Update tunable parameters (called from API thread). Returns new values."""
        self._init_tunable()
        with self._tunable_lock:
            for k, v in params.items():
                if k in self._tunable:
                    lo, hi = self._TUNABLE_RANGES[k]
                    self._tunable[k] = max(lo, min(hi, float(v)))
            # Log the change
            self._tunable_log.append({
                "timestamp": time.time(),
                "params": dict(self._tunable),
            })
            # Keep last 200 entries
            if len(self._tunable_log) > 200:
                self._tunable_log = self._tunable_log[-200:]
            return dict(self._tunable)

    def get_tunable_log(self) -> List[Dict[str, Any]]:
        """Return history of parameter changes."""
        self._init_tunable()
        with self._tunable_lock:
            return list(self._tunable_log)

    def add_games(self, game_results: List[Dict[str, Any]]) -> None:
        """Append game results (with PGN) to the stored games list."""
        with self._games_lock:
            for gr in game_results:
                if gr.get("pgn"):
                    self._games.append(gr)

    def get_games(self) -> List[Dict[str, Any]]:
        """Return all stored game results."""
        with self._games_lock:
            return list(self._games)


# Singleton instance
dashboard_state = DashboardState()


# ---------------------------------------------------------------------------
# Backward-compatible update_state (used by old code paths)
# ---------------------------------------------------------------------------

def update_state(**kwargs: Any) -> None:
    """Backward-compatible state update."""
    dashboard_state.push_update(kwargs)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

if _HAS_DEPS:
    app = FastAPI(title="Carlo MCTS Dashboard")

    @app.get("/", response_class=HTMLResponse)
    async def dashboard_page():
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/api/state")
    async def api_state():
        return JSONResponse(dashboard_state.get_snapshot())

    @app.get("/api/stream")
    async def api_stream():
        q = dashboard_state.subscribe()

        async def event_generator():
            try:
                while True:
                    try:
                        data = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield {"event": "update", "data": data}
                    except asyncio.TimeoutError:
                        yield {"event": "ping", "data": "keepalive"}
            except asyncio.CancelledError:
                pass
            finally:
                dashboard_state.unsubscribe(q)

        return EventSourceResponse(event_generator())

    @app.get("/api/leaderboard")
    async def api_leaderboard():
        snap = dashboard_state.get_snapshot()
        return JSONResponse(snap.get("leaderboard", [])[:10])

    @app.get("/tree", response_class=HTMLResponse)
    async def tree_page():
        return HTMLResponse(content=_TREE_VIEW_HTML)

    @app.get("/api/tree")
    async def api_tree():
        snap = dashboard_state.get_snapshot()
        return JSONResponse({
            "tree_data": snap.get("tree_data"),
            "q_vs_n": snap.get("q_vs_n", []),
            "tuning_config": snap.get("tuning_config", {}),
        })

    @app.get("/api/events")
    async def api_events():
        snap = dashboard_state.get_snapshot()
        return JSONResponse({
            "events": snap.get("recent_events", []),
            "timings": snap.get("iteration_timings", []),
        })

    @app.get("/api/config")
    async def get_config():
        """Return current tunable parameters."""
        return JSONResponse(dashboard_state.get_tunable())

    @app.post("/api/config")
    async def set_config(request_body: dict):
        """Update tunable parameters mid-run. Body: {"ucb_c": 1.5, "vl_w": 0.8}"""
        new_vals = dashboard_state.set_tunable(request_body)
        return JSONResponse(new_vals)

    @app.get("/api/config/log")
    async def get_config_log():
        """Return history of parameter changes."""
        return JSONResponse(dashboard_state.get_tunable_log())

    @app.get("/api/tuning-advice")
    async def get_tuning_advice():
        """Return current tuning recommendations."""
        snap = dashboard_state.get_snapshot()
        return JSONResponse(snap.get("tuning_advice", []))

    @app.get("/api/games")
    async def api_games():
        """Return all recorded game PGNs."""
        return JSONResponse(dashboard_state.get_games())

    @app.get("/games", response_class=HTMLResponse)
    async def games_page():
        return HTMLResponse(content=_GAMES_VIEWER_HTML)

    @app.get("/status")
    async def get_status():
        """Backward-compatible status endpoint."""
        snap = dashboard_state.get_snapshot()
        return JSONResponse({
            "status": snap.get("status", "idle"),
            "iterations": snap.get("iteration", 0),
            "tree_size": snap.get("tree_size", 0),
            "best_elo": snap.get("best_elo"),
        })

else:
    app = None


# ---------------------------------------------------------------------------
# Server launcher
# ---------------------------------------------------------------------------


def start_server(host: str = "0.0.0.0", port: int = 8000) -> Optional[threading.Thread]:
    """Launch uvicorn in a daemon thread. Returns the thread or None if deps missing."""
    if not _HAS_DEPS or app is None:
        return None

    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Give uvicorn a moment to bind
    time.sleep(0.5)
    return thread


# ---------------------------------------------------------------------------
# Inline HTML dashboard template
# ---------------------------------------------------------------------------

_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Carlo MCTS Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  :root {
    --bg: #0f1117; --surface: #1a1d27; --border: #2a2d3a;
    --text: #e1e4ed; --muted: #8b8fa3; --accent: #6c8cff;
    --green: #4ade80; --red: #f87171; --yellow: #fbbf24;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'SF Mono', 'Cascadia Code', 'Consolas', monospace;
    background: var(--bg); color: var(--text);
    padding: 16px; line-height: 1.5;
  }
  h1 { font-size: 1.3rem; font-weight: 600; margin-bottom: 12px; }
  h2 { font-size: 0.95rem; font-weight: 600; color: var(--muted); margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.05em; }
  .grid {
    display: grid; gap: 12px;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: auto auto auto;
  }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 16px;
  }
  .card.full { grid-column: 1 / -1; }
  .stats-row {
    display: flex; gap: 16px; flex-wrap: wrap;
  }
  .stat {
    flex: 1; min-width: 120px;
    text-align: center; padding: 8px;
  }
  .stat-value { font-size: 1.6rem; font-weight: 700; color: var(--accent); }
  .stat-label { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }
  .progress-bar {
    width: 100%; height: 6px; background: var(--border);
    border-radius: 3px; margin-top: 8px; overflow: hidden;
  }
  .progress-fill {
    height: 100%; background: var(--accent);
    border-radius: 3px; transition: width 0.4s ease;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  th { text-align: left; color: var(--muted); font-weight: 500; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  td { padding: 6px 8px; border-bottom: 1px solid var(--border); }
  tr:hover td { background: rgba(108,140,255,0.05); }
  .elo-up { color: var(--green); }
  .elo-down { color: var(--red); }
  .status-dot {
    display: inline-block; width: 8px; height: 8px;
    border-radius: 50%; margin-right: 6px;
  }
  .status-dot.running { background: var(--green); animation: pulse 1.5s infinite; }
  .status-dot.idle { background: var(--muted); }
  .status-dot.completed { background: var(--accent); }
  .status-dot.disconnected { background: var(--red); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
  .header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 16px;
  }
  .conn-status { font-size: 0.8rem; color: var(--muted); }
  .nav-link { color: var(--accent); text-decoration: none; font-size: 0.85rem; margin-right: 16px; }
  .nav-link:hover { text-decoration: underline; }
  canvas { max-height: 300px; }
  @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="header">
  <h1>Carlo MCTS Dashboard</h1>
  <div>
    <a href="/tree" class="nav-link">Tree View</a>
    <a href="/games" class="nav-link">Games</a>
  </div>
  <span class="conn-status">
    <span id="connDot" class="status-dot idle"></span>
    <span id="connText">Connecting...</span>
  </span>
</div>

<!-- Stats Panel -->
<div class="card full" style="margin-bottom: 12px;">
  <div class="stats-row">
    <div class="stat">
      <div class="stat-value" id="iterVal">0/0</div>
      <div class="stat-label">Iterations</div>
    </div>
    <div class="stat">
      <div class="stat-value" id="treeVal">0</div>
      <div class="stat-label">Tree Size</div>
    </div>
    <div class="stat">
      <div class="stat-value" id="gamesVal">0</div>
      <div class="stat-label">Total Games</div>
    </div>
    <div class="stat">
      <div class="stat-value" id="eloVal">--</div>
      <div class="stat-label">Best Elo</div>
    </div>
    <div class="stat">
      <div class="stat-value" id="timeVal">0s</div>
      <div class="stat-label">Elapsed</div>
    </div>
  </div>
  <div class="progress-bar"><div class="progress-fill" id="progressFill" style="width:0%"></div></div>
</div>

<div class="grid">
  <!-- Elo Trajectory Chart -->
  <div class="card">
    <h2>Elo Trajectories (Top 10)</h2>
    <canvas id="eloChart"></canvas>
  </div>

  <!-- Elo Distribution -->
  <div class="card">
    <h2>Elo Distribution</h2>
    <canvas id="distChart"></canvas>
  </div>

  <!-- Leaderboard -->
  <div class="card">
    <h2>Leaderboard</h2>
    <table>
      <thead><tr><th>#</th><th>Variant</th><th>Elo</th><th>Games</th><th>Win%</th><th>Mutation</th></tr></thead>
      <tbody id="lbBody"></tbody>
    </table>
  </div>

  <!-- Tree Depth -->
  <div class="card">
    <h2>Tree Depth Distribution</h2>
    <canvas id="depthChart"></canvas>
  </div>
</div>

<script>
// Deterministic colors per variant ID
const colorCache = {};
function variantColor(vid) {
  if (colorCache[vid]) return colorCache[vid];
  let hash = 0;
  for (let i = 0; i < vid.length; i++) hash = ((hash << 5) - hash + vid.charCodeAt(i)) | 0;
  const h = ((hash % 360) + 360) % 360;
  colorCache[vid] = `hsl(${h}, 70%, 60%)`;
  return colorCache[vid];
}

function formatTime(s) {
  if (s < 60) return Math.round(s) + 's';
  if (s < 3600) return Math.floor(s/60) + 'm ' + Math.round(s%60) + 's';
  return Math.floor(s/3600) + 'h ' + Math.floor((s%3600)/60) + 'm';
}

// Chart.js defaults
Chart.defaults.color = '#8b8fa3';
Chart.defaults.borderColor = '#2a2d3a';
Chart.defaults.font.family = "'SF Mono','Cascadia Code','Consolas',monospace";
Chart.defaults.font.size = 11;

const eloCtx = document.getElementById('eloChart').getContext('2d');
const eloChart = new Chart(eloCtx, {
  type: 'line',
  data: { labels: [], datasets: [] },
  options: {
    responsive: true, maintainAspectRatio: false,
    animation: { duration: 300 },
    plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, padding: 8 } } },
    scales: {
      x: { title: { display: true, text: 'Game #' }, ticks: { maxTicksLimit: 10 } },
      y: { title: { display: true, text: 'Elo' } }
    },
    elements: { point: { radius: 0 }, line: { tension: 0.2, borderWidth: 2 } }
  }
});

const distCtx = document.getElementById('distChart').getContext('2d');
const distChart = new Chart(distCtx, {
  type: 'bar',
  data: { labels: [], datasets: [{ label: 'Variants', data: [], backgroundColor: 'rgba(108,140,255,0.6)', borderColor: '#6c8cff', borderWidth: 1 }] },
  options: {
    responsive: true, maintainAspectRatio: false,
    animation: { duration: 300 },
    plugins: { legend: { display: false } },
    scales: {
      x: { title: { display: true, text: 'Elo Range' } },
      y: { title: { display: true, text: 'Count' }, beginAtZero: true, ticks: { stepSize: 1 } }
    }
  }
});

const depthCtx = document.getElementById('depthChart').getContext('2d');
const depthChart = new Chart(depthCtx, {
  type: 'bar',
  data: { labels: [], datasets: [{ label: 'Nodes', data: [], backgroundColor: 'rgba(74,222,128,0.6)', borderColor: '#4ade80', borderWidth: 1 }] },
  options: {
    responsive: true, maintainAspectRatio: false,
    animation: { duration: 300 },
    plugins: { legend: { display: false } },
    scales: {
      x: { title: { display: true, text: 'Depth' } },
      y: { title: { display: true, text: 'Nodes' }, beginAtZero: true, ticks: { stepSize: 1 } }
    }
  }
});

function updateDashboard(data) {
  // Stats
  document.getElementById('iterVal').textContent = data.iteration + '/' + data.total_iterations;
  document.getElementById('treeVal').textContent = data.tree_size;
  document.getElementById('gamesVal').textContent = data.total_games;
  document.getElementById('eloVal').textContent = data.best_elo != null ? Math.round(data.best_elo) : '--';
  document.getElementById('timeVal').textContent = formatTime(data.elapsed || 0);

  const pct = data.total_iterations > 0 ? (data.iteration / data.total_iterations * 100) : 0;
  document.getElementById('progressFill').style.width = pct + '%';

  // Status dot
  const dot = document.getElementById('connDot');
  dot.className = 'status-dot ' + (data.status || 'idle');

  // Elo trajectories
  if (data.elo_trajectories && Object.keys(data.elo_trajectories).length > 0) {
    const traj = data.elo_trajectories;
    const vids = Object.keys(traj);
    const maxLen = Math.max(...vids.map(v => traj[v].length));
    eloChart.data.labels = Array.from({length: maxLen}, (_, i) => i + 1);
    eloChart.data.datasets = vids.map(vid => ({
      label: vid.substring(0, 8),
      data: traj[vid],
      borderColor: variantColor(vid),
      backgroundColor: 'transparent',
      pointRadius: 0,
      tension: 0.2,
      borderWidth: 2
    }));
    eloChart.update('none');
  }

  // Elo distribution
  if (data.elo_distribution && data.elo_distribution.length > 0) {
    distChart.data.labels = data.elo_distribution.map(b => b.label);
    distChart.data.datasets[0].data = data.elo_distribution.map(b => b.count);
    distChart.update('none');
  }

  // Tree depth
  if (data.tree_depth_histogram && data.tree_depth_histogram.length > 0) {
    depthChart.data.labels = data.tree_depth_histogram.map(b => 'D' + b.depth);
    depthChart.data.datasets[0].data = data.tree_depth_histogram.map(b => b.count);
    depthChart.update('none');
  }

  // Leaderboard
  const tbody = document.getElementById('lbBody');
  if (data.leaderboard && data.leaderboard.length > 0) {
    tbody.innerHTML = data.leaderboard.map((row, i) => {
      const eloClass = row.elo >= 1200 ? 'elo-up' : 'elo-down';
      return `<tr>
        <td>${i + 1}</td>
        <td title="${row.variant_id}"><span style="color:${variantColor(row.variant_id)}">&#9632;</span> ${row.variant_id.substring(0, 12)}</td>
        <td class="${eloClass}">${Math.round(row.elo)}</td>
        <td>${row.games}</td>
        <td>${row.win_rate != null ? (row.win_rate * 100).toFixed(1) + '%' : '--'}</td>
        <td>${row.mutation_type || 'root'}</td>
      </tr>`;
    }).join('');
  }
}

// SSE with auto-reconnect
let evtSource = null;
function connect() {
  const connDot = document.getElementById('connDot');
  const connText = document.getElementById('connText');

  evtSource = new EventSource('/api/stream');

  evtSource.addEventListener('update', function(e) {
    connDot.className = 'status-dot running';
    connText.textContent = 'Live';
    try { updateDashboard(JSON.parse(e.data)); } catch(err) { console.error('Parse error:', err); }
  });

  evtSource.addEventListener('ping', function() {
    // keep-alive, no action needed
  });

  evtSource.onopen = function() {
    connDot.className = 'status-dot running';
    connText.textContent = 'Connected';
  };

  evtSource.onerror = function() {
    connDot.className = 'status-dot disconnected';
    connText.textContent = 'Reconnecting...';
    evtSource.close();
    setTimeout(connect, 3000);
  };
}

// Initial load via polling, then switch to SSE
fetch('/api/state')
  .then(r => r.json())
  .then(data => updateDashboard(data))
  .catch(() => {});

connect();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Games viewer page (chessboard.js)
# ---------------------------------------------------------------------------

_GAMES_VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Carlo - Game Viewer</title>
<link rel="stylesheet"
  href="https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/chessboard-1.0.0.min.css">
<style>
  :root {
    --bg: #0f1117; --surface: #1a1d27; --border: #2a2d3a;
    --text: #e1e4ed; --muted: #8b8fa3; --accent: #6c8cff;
    --green: #4ade80; --red: #f87171; --yellow: #fbbf24;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'SF Mono', 'Cascadia Code', 'Consolas', monospace;
    background: var(--bg); color: var(--text);
    min-height: 100vh;
  }
  .top-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 16px; border-bottom: 1px solid var(--border);
    background: var(--surface);
  }
  .top-bar h1 { font-size: 1.1rem; font-weight: 600; }
  .nav-link { color: var(--accent); text-decoration: none; font-size: 0.85rem; margin-left: 16px; }
  .nav-link:hover { text-decoration: underline; }
  .container {
    max-width: 1100px; margin: 0 auto; padding: 1rem;
    display: flex; gap: 1.5rem; flex-wrap: wrap; justify-content: center;
  }
  .board-panel { flex: 0 0 auto; }
  #board { width: 480px; }
  .side-panel {
    flex: 1 1 300px; max-width: 420px;
    display: flex; flex-direction: column; gap: 0.75rem;
  }
  .controls {
    display: flex; gap: 0.5rem; justify-content: center;
    margin-top: 0.75rem; flex-wrap: wrap;
  }
  .controls button {
    background: var(--surface); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 0.5rem 1rem; cursor: pointer; font-size: 1rem;
    transition: background 0.15s;
  }
  .controls button:hover { background: #0f3460; }
  .controls button.active { background: var(--red); border-color: var(--red); }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 0.75rem; font-size: 0.85rem; line-height: 1.5;
  }
  .card .label { color: var(--muted); }
  .card .value { color: #fff; font-weight: 600; }
  .move-list {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 8px; padding: 0.75rem;
    flex: 1 1 0; overflow-y: auto; max-height: 320px;
    font-size: 0.85rem; line-height: 1.8;
  }
  .move-list .move-number { color: #666; margin-right: 0.25rem; }
  .move-list .move {
    cursor: pointer; padding: 0.1rem 0.35rem; border-radius: 3px;
    transition: background 0.1s;
  }
  .move-list .move:hover { background: #0f3460; }
  .move-list .move.current { background: var(--red); color: #fff; }
  .game-select-wrap { }
  .game-select-wrap select {
    width: 100%; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 4px;
    padding: 0.5rem; font-size: 0.82rem; font-family: inherit;
  }
  .status-bar {
    text-align: center; font-size: 0.9rem; padding: 0.25rem;
    color: #ccc; min-height: 1.5em;
  }
  .game-count { font-size: 0.8rem; color: var(--muted); text-align: center; }
  @media (max-width: 700px) {
    #board { width: 95vw; }
    .side-panel { max-width: 95vw; }
  }
</style>
</head>
<body>

<div class="top-bar">
  <h1>Carlo - Game Viewer</h1>
  <div>
    <a href="/" class="nav-link">Dashboard</a>
    <a href="/tree" class="nav-link">Tree View</a>
  </div>
</div>

<div class="container">
  <div class="board-panel">
    <div id="board"></div>
    <div class="controls">
      <button id="btn-start" title="Go to start">&#x23EE;</button>
      <button id="btn-prev" title="Previous move">&#x25C0;</button>
      <button id="btn-play" title="Auto-play">&#x25B6;</button>
      <button id="btn-next" title="Next move">&#x25B6;&#x258F;</button>
      <button id="btn-end" title="Go to end">&#x23ED;</button>
      <button id="btn-flip" title="Flip board">&#x21C5;</button>
    </div>
    <div class="status-bar" id="status">No games yet</div>
  </div>

  <div class="side-panel">
    <div class="game-select-wrap">
      <select id="game-select"><option value="">-- no games yet --</option></select>
    </div>
    <div class="game-count" id="game-count"></div>

    <div class="card" id="game-info">
      <div><span class="label">White: </span><span class="value" id="info-white">-</span></div>
      <div><span class="label">Black: </span><span class="value" id="info-black">-</span></div>
      <div><span class="label">Result: </span><span class="value" id="info-result">-</span></div>
      <div><span class="label">Termination: </span><span class="value" id="info-term">-</span></div>
      <div><span class="label">Moves: </span><span class="value" id="info-moves">-</span></div>
    </div>

    <div class="move-list" id="move-list"></div>
  </div>
</div>

<script src="https://code.jquery.com/jquery-3.7.1.min.js"></script>
<script src="https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/chessboard-1.0.0.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/chess.js/0.10.3/chess.min.js"></script>
<script>
(function() {
  'use strict';

  var games = [];
  var currentGame = null;
  var moveIndex = -1;
  var autoplayTimer = null;
  var orientation = 'white';
  var knownCount = 0;

  var board = Chessboard('board', {
    position: 'start',
    pieceTheme: 'https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/img/chesspieces/wikipedia/{piece}.png',
    appearSpeed: 150, moveSpeed: 150,
  });

  function parsePGN(pgnStr) {
    var chess = new Chess();
    var headers = {};
    var headerRegex = /\[(\w+)\s+"([^"]*)"\]/g;
    var m;
    while ((m = headerRegex.exec(pgnStr)) !== null) headers[m[1]] = m[2];
    chess.load_pgn(pgnStr);
    var history = chess.history({ verbose: true });
    chess.reset();
    if (headers.FEN) chess.load(headers.FEN);
    var startFen = chess.fen();
    var moves = [];
    for (var j = 0; j < history.length; j++) {
      var h = history[j];
      chess.move(h.san);
      moves.push({ san: h.san, fen: chess.fen(), color: h.color });
    }
    return { headers: headers, moves: moves, startFen: startFen, pgn: pgnStr };
  }

  function loadGame(game) {
    stopAutoplay();
    currentGame = game;
    moveIndex = -1;
    board.position(game.startFen, false);
    renderMoveList();
    updateInfo();
    updateStatus();
  }

  function goToMove(idx) {
    if (!currentGame) return;
    idx = Math.max(-1, Math.min(idx, currentGame.moves.length - 1));
    moveIndex = idx;
    board.position(idx === -1 ? currentGame.startFen : currentGame.moves[idx].fen);
    highlightCurrentMove();
    updateStatus();
  }

  function renderMoveList() {
    var el = document.getElementById('move-list');
    if (!currentGame) { el.innerHTML = ''; return; }
    var html = '';
    for (var i = 0; i < currentGame.moves.length; i++) {
      var mv = currentGame.moves[i];
      if (mv.color === 'w') {
        html += '<span class="move-number">' + (Math.floor(i/2)+1) + '.</span>';
      }
      html += '<span class="move" data-idx="' + i + '">' + mv.san + '</span> ';
      if (mv.color === 'b') html += ' ';
    }
    el.innerHTML = html;
    el.querySelectorAll('.move').forEach(function(span) {
      span.addEventListener('click', function() { goToMove(parseInt(this.dataset.idx)); });
    });
  }

  function highlightCurrentMove() {
    document.querySelectorAll('.move-list .move').forEach(function(el) { el.classList.remove('current'); });
    if (moveIndex >= 0) {
      var el = document.querySelector('.move[data-idx="' + moveIndex + '"]');
      if (el) { el.classList.add('current'); el.scrollIntoView({ block: 'nearest' }); }
    }
  }

  function updateInfo() {
    if (!currentGame) return;
    var h = currentGame.headers;
    document.getElementById('info-white').textContent = h.White || '-';
    document.getElementById('info-black').textContent = h.Black || '-';
    document.getElementById('info-result').textContent = h.Result || '-';
    document.getElementById('info-term').textContent = h.Termination || '-';
    document.getElementById('info-moves').textContent = currentGame.moves.length;
  }

  function updateStatus() {
    var el = document.getElementById('status');
    if (!currentGame) { el.textContent = 'No games yet'; return; }
    if (moveIndex === -1) el.textContent = 'Starting position';
    else if (moveIndex === currentGame.moves.length - 1)
      el.textContent = 'Game over \u2013 ' + (currentGame.headers.Result || '?');
    else {
      var mv = currentGame.moves[moveIndex];
      el.textContent = 'Move ' + (Math.floor(moveIndex/2)+1) + (mv.color==='w'?'':'...') + ' ' + mv.san;
    }
  }

  function stopAutoplay() {
    if (autoplayTimer) { clearInterval(autoplayTimer); autoplayTimer = null; }
    document.getElementById('btn-play').classList.remove('active');
    document.getElementById('btn-play').innerHTML = '&#x25B6;';
  }

  function toggleAutoplay() {
    if (autoplayTimer) { stopAutoplay(); return; }
    if (!currentGame) return;
    document.getElementById('btn-play').classList.add('active');
    document.getElementById('btn-play').innerHTML = '&#x23F8;';
    autoplayTimer = setInterval(function() {
      if (moveIndex >= currentGame.moves.length - 1) { stopAutoplay(); return; }
      goToMove(moveIndex + 1);
    }, 800);
  }

  document.getElementById('btn-start').addEventListener('click', function() { goToMove(-1); });
  document.getElementById('btn-prev').addEventListener('click', function() { goToMove(moveIndex - 1); });
  document.getElementById('btn-next').addEventListener('click', function() { goToMove(moveIndex + 1); });
  document.getElementById('btn-end').addEventListener('click', function() {
    if (currentGame) goToMove(currentGame.moves.length - 1);
  });
  document.getElementById('btn-play').addEventListener('click', toggleAutoplay);
  document.getElementById('btn-flip').addEventListener('click', function() {
    orientation = orientation === 'white' ? 'black' : 'white';
    board.orientation(orientation);
  });

  document.addEventListener('keydown', function(e) {
    if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === 'ArrowLeft') { e.preventDefault(); goToMove(moveIndex - 1); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); goToMove(moveIndex + 1); }
    else if (e.key === 'Home') { e.preventDefault(); goToMove(-1); }
    else if (e.key === 'End' && currentGame) { e.preventDefault(); goToMove(currentGame.moves.length - 1); }
    else if (e.key === ' ') { e.preventDefault(); toggleAutoplay(); }
  });

  document.getElementById('game-select').addEventListener('change', function(e) {
    var idx = parseInt(e.target.value);
    if (!isNaN(idx) && games[idx]) loadGame(games[idx]);
  });

  function rebuildSelect() {
    var select = document.getElementById('game-select');
    select.innerHTML = '';
    if (games.length === 0) {
      select.innerHTML = '<option value="">-- no games yet --</option>';
      return;
    }
    games.forEach(function(g, i) {
      var w = g.headers.White || '?';
      var b = g.headers.Black || '?';
      var r = g.headers.Result || '?';
      var opt = document.createElement('option');
      opt.value = i;
      opt.textContent = 'Game ' + (i+1) + ': ' + w.substring(0,10) + ' vs ' + b.substring(0,10) + ' (' + r + ') \u2013 ' + g.moves.length + ' moves';
      select.appendChild(opt);
    });
    document.getElementById('game-count').textContent = games.length + ' game(s) recorded';
  }

  function loadGamesFromAPI(data) {
    var newGames = [];
    for (var i = knownCount; i < data.length; i++) {
      var item = data[i];
      var pgnStr = typeof item === 'string' ? item : item.pgn;
      if (!pgnStr) continue;
      try {
        var g = parsePGN(pgnStr);
        if (g.moves.length > 0) newGames.push(g);
      } catch(e) { console.warn('PGN parse error:', e); }
    }
    if (newGames.length > 0) {
      games = games.concat(newGames);
      knownCount = data.length;
      rebuildSelect();
      if (games.length === newGames.length) {
        document.getElementById('game-select').value = 0;
        loadGame(games[0]);
      }
    }
  }

  function fetchGames() {
    fetch('/api/games')
      .then(function(r) { return r.json(); })
      .then(function(data) { if (Array.isArray(data)) loadGamesFromAPI(data); })
      .catch(function() {});
  }

  fetchGames();
  setInterval(fetchGames, 5000);

  $(window).on('resize', board.resize);
})();
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# Tree visualization page (D3.js)
# ---------------------------------------------------------------------------

_TREE_VIEW_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Carlo - Tree View</title>
<script src="https://cdn.jsdelivr.net/npm/d3@7"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  :root {
    --bg: #0f1117; --surface: #1a1d27; --border: #2a2d3a;
    --text: #e1e4ed; --muted: #8b8fa3; --accent: #6c8cff;
    --green: #4ade80; --red: #f87171; --yellow: #fbbf24;
    --q-bad: #ef4444; --q-mid: #f59e0b; --q-good: #22c55e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'SF Mono', 'Cascadia Code', 'Consolas', monospace;
    background: var(--bg); color: var(--text);
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  .top-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 16px; border-bottom: 1px solid var(--border);
    background: var(--surface); flex-shrink: 0;
  }
  .top-bar h1 { font-size: 1.1rem; font-weight: 600; }
  .nav-link { color: var(--accent); text-decoration: none; font-size: 0.85rem; margin-left: 16px; }
  .nav-link:hover { text-decoration: underline; }
  .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
  .status-dot.running { background: var(--green); animation: pulse 1.5s infinite; }
  .status-dot.idle { background: var(--muted); }
  .status-dot.completed { background: var(--accent); }
  .status-dot.disconnected { background: var(--red); }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

  .main-layout {
    display: flex; flex: 1; overflow: hidden;
  }

  /* Tree canvas area */
  .tree-panel {
    flex: 1; position: relative; overflow: hidden;
    background: var(--bg);
  }
  .tree-panel svg { width: 100%; height: 100%; }

  /* Right sidebar */
  .sidebar {
    width: 420px; border-left: 1px solid var(--border);
    background: var(--surface); overflow-y: auto;
    display: flex; flex-direction: column;
  }
  .sidebar-section {
    padding: 12px 16px; border-bottom: 1px solid var(--border);
  }
  .sidebar-section h2 {
    font-size: 0.8rem; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;
  }

  /* Node info */
  .node-info-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px;
  }
  .node-stat { text-align: center; padding: 4px; background: var(--bg); border-radius: 4px; }
  .node-stat-val { font-size: 1.1rem; font-weight: 700; color: var(--accent); }
  .node-stat-lbl { font-size: 0.65rem; color: var(--muted); }

  /* UCB breakdown bars */
  .ucb-row { display: flex; align-items: center; margin: 3px 0; font-size: 0.75rem; }
  .ucb-label { width: 70px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; }
  .ucb-bar-wrap { flex: 1; display: flex; height: 14px; background: var(--bg); border-radius: 3px; overflow: hidden; margin: 0 6px; }
  .ucb-q { background: var(--accent); height: 100%; }
  .ucb-e { background: var(--yellow); height: 100%; }
  .ucb-val { width: 45px; text-align: right; font-size: 0.7rem; }

  /* Config display */
  .config-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 4px; font-size: 0.78rem;
  }
  .config-key { color: var(--muted); }
  .config-val { color: var(--accent); text-align: right; }

  /* Sliders */
  .slider-group { display: flex; flex-direction: column; gap: 8px; }
  .slider-row { display: flex; align-items: center; gap: 6px; }
  .slider-label { font-size: 0.75rem; color: var(--muted); width: 100px; flex-shrink: 0; }
  .slider-hint { font-size: 0.6rem; opacity: 0.6; }
  .slider {
    flex: 1; -webkit-appearance: none; appearance: none;
    height: 4px; background: var(--border); border-radius: 2px; outline: none;
  }
  .slider::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none;
    width: 14px; height: 14px; background: var(--accent);
    border-radius: 50%; cursor: pointer;
  }
  .slider::-moz-range-thumb {
    width: 14px; height: 14px; background: var(--accent);
    border-radius: 50%; cursor: pointer; border: none;
  }
  .slider-val {
    width: 40px; text-align: right; font-size: 0.8rem;
    color: var(--accent); font-weight: 600;
  }

  /* Tuning advisor */
  .advice-panel { display: flex; flex-direction: column; gap: 4px; max-height: 240px; overflow-y: auto; }
  .advice-item {
    padding: 6px 8px; border-radius: 4px; font-size: 0.73rem;
    border-left: 3px solid var(--muted); background: var(--bg);
    cursor: pointer; transition: background 0.15s;
  }
  .advice-item:hover { background: rgba(108,140,255,0.08); }
  .advice-item.critical { border-left-color: var(--red); }
  .advice-item.warning { border-left-color: var(--yellow); }
  .advice-item.info { border-left-color: var(--accent); }
  .advice-item.ok { border-left-color: var(--green); }
  .advice-severity {
    font-size: 0.6rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 2px;
  }
  .advice-severity.critical { color: var(--red); }
  .advice-severity.warning { color: var(--yellow); }
  .advice-severity.info { color: var(--accent); }
  .advice-severity.ok { color: var(--green); }
  .advice-short { font-weight: 600; color: var(--text); }
  .advice-detail { color: var(--muted); margin-top: 2px; display: none; font-size: 0.68rem; line-height: 1.4; }
  .advice-item.expanded .advice-detail { display: block; }
  .advice-direction {
    display: inline-block; font-size: 0.65rem; padding: 1px 5px;
    border-radius: 3px; margin-left: 4px; font-weight: 600;
  }
  .advice-direction.increase { background: rgba(74,222,128,0.15); color: var(--green); }
  .advice-direction.decrease { background: rgba(248,113,113,0.15); color: var(--red); }
  .advice-direction.keep { background: rgba(108,140,255,0.15); color: var(--accent); }

  /* Diagnostics */
  .diag-grid { display: flex; flex-direction: column; gap: 6px; }
  .diag-item { }
  .diag-bar-wrap {
    width: 100%; height: 8px; background: var(--bg);
    border-radius: 4px; overflow: hidden; margin-bottom: 2px;
  }
  .diag-bar {
    height: 100%; background: var(--accent); border-radius: 4px;
    transition: width 0.3s ease;
  }
  .diag-bar.entropy { background: var(--green); }
  .diag-bar.conc { background: var(--yellow); }
  .diag-label { font-size: 0.7rem; color: var(--muted); }

  /* Event log */
  .event-log {
    max-height: 200px; overflow-y: auto; font-size: 0.7rem;
  }
  .event-row { display: flex; gap: 6px; padding: 2px 0; border-bottom: 1px solid var(--bg); }
  .event-type { color: var(--yellow); width: 70px; }
  .event-node { color: var(--accent); width: 64px; }
  .event-data { color: var(--muted); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

  canvas { max-height: 180px; }

  /* Tree node styling */
  .node circle { cursor: pointer; stroke-width: 2.5px; }
  .node text { font-size: 10px; fill: var(--muted); }
  .node .vl-badge { fill: var(--red); }
  .link { fill: none; stroke: var(--border); stroke-width: 1.5px; }

  /* Legend */
  .legend {
    display: flex; gap: 12px; font-size: 0.7rem; color: var(--muted);
    padding: 6px 16px; flex-wrap: wrap;
  }
  .legend-item { display: flex; align-items: center; gap: 4px; }
  .legend-swatch { width: 12px; height: 12px; border-radius: 50%; }

  /* Tooltip */
  .tooltip {
    position: absolute; background: var(--surface); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 12px; font-size: 0.75rem;
    pointer-events: none; opacity: 0; transition: opacity 0.15s;
    z-index: 100; max-width: 250px;
  }
  .tooltip.show { opacity: 1; }
</style>
</head>
<body>
<div class="top-bar">
  <div style="display:flex;align-items:center;gap:12px">
    <h1>MCTS Tree</h1>
    <span style="font-size:0.8rem;color:var(--muted)">
      <span id="connDot" class="status-dot idle"></span>
      <span id="statusText">Connecting</span>
    </span>
  </div>
  <div>
    <span id="iterInfo" style="font-size:0.8rem;color:var(--muted);margin-right:16px"></span>
    <a href="/" class="nav-link">Dashboard</a>
    <a href="/games" class="nav-link">Games</a>
  </div>
</div>

<div class="legend">
  <div class="legend-item"><div class="legend-swatch" style="background:var(--q-bad)"></div> Low Q</div>
  <div class="legend-item"><div class="legend-swatch" style="background:var(--q-mid)"></div> Mid Q</div>
  <div class="legend-item"><div class="legend-swatch" style="background:var(--q-good)"></div> High Q</div>
  <div class="legend-item"><div class="legend-swatch" style="background:transparent;border:2px solid var(--yellow)"></div> High UCB</div>
  <div class="legend-item"><div class="legend-swatch" style="background:transparent;border:2px solid var(--red)"></div> Virtual Loss</div>
  <div class="legend-item" style="color:var(--muted)">Size = log(N+1)</div>
</div>

<div class="main-layout">
  <!-- Tree visualization -->
  <div class="tree-panel" id="treePanel">
    <svg id="treeSvg"></svg>
    <div class="tooltip" id="tooltip"></div>
  </div>

  <!-- Right sidebar -->
  <div class="sidebar">
    <!-- Selected node info -->
    <div class="sidebar-section" id="nodeSection">
      <h2>Selected Node <span id="selectedId" style="color:var(--accent)"></span></h2>
      <div class="node-info-grid" id="nodeInfoGrid">
        <div class="node-stat"><div class="node-stat-val" id="nQ">--</div><div class="node-stat-lbl">Q Value</div></div>
        <div class="node-stat"><div class="node-stat-val" id="nN">--</div><div class="node-stat-lbl">Visits (N)</div></div>
        <div class="node-stat"><div class="node-stat-val" id="nW">--</div><div class="node-stat-lbl">Total W</div></div>
        <div class="node-stat"><div class="node-stat-val" id="nVL">--</div><div class="node-stat-lbl">Virtual Loss</div></div>
        <div class="node-stat"><div class="node-stat-val" id="nPUCT">--</div><div class="node-stat-lbl">PUCT Score</div></div>
        <div class="node-stat"><div class="node-stat-val" id="nDepth">--</div><div class="node-stat-lbl">Depth</div></div>
        <div class="node-stat"><div class="node-stat-val" id="nMut">--</div><div class="node-stat-lbl">Mutation</div></div>
        <div class="node-stat"><div class="node-stat-val" id="nKids">--</div><div class="node-stat-lbl">Children</div></div>
      </div>
    </div>

    <!-- UCB breakdown for children -->
    <div class="sidebar-section">
      <h2>Children UCB Breakdown</h2>
      <div id="ucbBreakdown" style="max-height:200px;overflow-y:auto">
        <div style="color:var(--muted);font-size:0.78rem">Click a node to inspect</div>
      </div>
    </div>

    <!-- Q vs N scatter -->
    <div class="sidebar-section">
      <h2>Reward vs Visits</h2>
      <canvas id="qnChart" height="160"></canvas>
    </div>

    <!-- Iteration timing -->
    <div class="sidebar-section">
      <h2>Iteration Timing (ms)</h2>
      <canvas id="timingChart" height="140"></canvas>
    </div>

    <!-- Tuning advisor -->
    <div class="sidebar-section">
      <h2>Tuning Advisor</h2>
      <div id="advicePanel" class="advice-panel">
        <div class="advice-item info">Waiting for data...</div>
      </div>
    </div>

    <!-- Live tuning sliders -->
    <div class="sidebar-section">
      <h2>Live Tuning</h2>
      <div class="slider-group">
        <div class="slider-row">
          <label class="slider-label">ucb_c <span class="slider-hint">(exploration)</span></label>
          <input type="range" id="sliderUcbC" min="0" max="5" step="0.05" value="1.25" class="slider">
          <span class="slider-val" id="valUcbC">1.25</span>
        </div>
        <div class="slider-row">
          <label class="slider-label">vl_n <span class="slider-hint">(visit inflation)</span></label>
          <input type="range" id="sliderVlN" min="0" max="5" step="0.1" value="1.0" class="slider">
          <span class="slider-val" id="valVlN">1.0</span>
        </div>
        <div class="slider-row">
          <label class="slider-label">vl_w <span class="slider-hint">(reward penalty)</span></label>
          <input type="range" id="sliderVlW" min="0" max="5" step="0.1" value="1.0" class="slider">
          <span class="slider-val" id="valVlW">1.0</span>
        </div>
      </div>
      <div class="config-grid" style="margin-top:8px">
        <span class="config-key">backup</span><span class="config-val" id="cfgBackup">--</span>
        <span class="config-key">branch_f</span><span class="config-val" id="cfgBranch">--</span>
      </div>
    </div>

    <!-- Exploration diagnostics -->
    <div class="sidebar-section">
      <h2>Exploration Diagnostics</h2>
      <div class="diag-grid" id="diagGrid">
        <div class="diag-item">
          <div class="diag-bar-wrap"><div class="diag-bar" id="diagExploreBar" style="width:50%"></div></div>
          <div class="diag-label">Explore ratio: <span id="diagExploreVal">--</span></div>
        </div>
        <div class="diag-item">
          <div class="diag-bar-wrap"><div class="diag-bar entropy" id="diagEntropyBar" style="width:50%"></div></div>
          <div class="diag-label">Spread entropy: <span id="diagEntropyVal">--</span></div>
        </div>
        <div class="diag-item">
          <div class="diag-bar-wrap"><div class="diag-bar conc" id="diagConcBar" style="width:50%"></div></div>
          <div class="diag-label">Visit concentration: <span id="diagConcVal">--</span></div>
        </div>
        <div class="diag-item">
          <div class="diag-label">Active subtrees: <span id="diagSubtrees">--</span></div>
        </div>
      </div>
    </div>

    <!-- Event log -->
    <div class="sidebar-section" style="flex:1;min-height:0">
      <h2>Event Log</h2>
      <div class="event-log" id="eventLog"></div>
    </div>
  </div>
</div>

<script>
// ── Shared utilities ──
const colorCache = {};
function variantColor(vid) {
  if (colorCache[vid]) return colorCache[vid];
  let h = 0;
  for (let i = 0; i < vid.length; i++) h = ((h << 5) - h + vid.charCodeAt(i)) | 0;
  h = ((h % 360) + 360) % 360;
  colorCache[vid] = `hsl(${h}, 70%, 60%)`;
  return colorCache[vid];
}

function qColor(q) {
  // Map Q [0,1] → red → yellow → green
  if (q <= 0.3) return `rgb(${239}, ${68 + q/0.3*100|0}, ${68})`;
  if (q <= 0.6) return `rgb(${245}, ${158}, ${11 + (q-0.3)/0.3*60|0})`;
  return `rgb(${34 + (1-q)/0.4*100|0}, ${197}, ${94})`;
}

// ── Chart.js setup ──
Chart.defaults.color = '#8b8fa3';
Chart.defaults.borderColor = '#2a2d3a';
Chart.defaults.font.family = "'SF Mono','Cascadia Code','Consolas',monospace";
Chart.defaults.font.size = 10;

// Q vs N scatter
const qnChart = new Chart(document.getElementById('qnChart'), {
  type: 'scatter',
  data: { datasets: [{ label: 'Nodes', data: [], backgroundColor: 'rgba(108,140,255,0.6)', pointRadius: 5, pointHoverRadius: 7 }] },
  options: {
    responsive: true, maintainAspectRatio: false, animation: { duration: 200 },
    plugins: { legend: { display: false }, tooltip: {
      callbacks: { label: ctx => `${ctx.raw.id}: Q=${ctx.raw.y.toFixed(3)} N=${ctx.raw.x}` }
    }},
    scales: {
      x: { title: { display: true, text: 'Visits (N)' }, beginAtZero: true },
      y: { title: { display: true, text: 'Q Value' }, min: 0, max: 1 }
    }
  }
});

// Iteration timing stacked bar
const timingChart = new Chart(document.getElementById('timingChart'), {
  type: 'bar',
  data: {
    labels: [],
    datasets: [
      { label: 'Select', data: [], backgroundColor: 'rgba(108,140,255,0.7)', stack: 'a' },
      { label: 'Expand', data: [], backgroundColor: 'rgba(251,191,36,0.7)', stack: 'a' },
      { label: 'Evaluate', data: [], backgroundColor: 'rgba(239,68,68,0.7)', stack: 'a' },
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false, animation: { duration: 200 },
    plugins: { legend: { position: 'bottom', labels: { boxWidth: 8, padding: 4 } } },
    scales: {
      x: { title: { display: true, text: 'Iteration' }, stacked: true },
      y: { title: { display: true, text: 'ms' }, stacked: true, beginAtZero: true }
    }
  }
});

// ── D3 Tree ──
const svg = d3.select('#treeSvg');
const panel = document.getElementById('treePanel');
const tooltip = document.getElementById('tooltip');
let g; // main transform group
let selectedNode = null;
let currentTreeData = null;

function initTree() {
  const w = panel.clientWidth, h = panel.clientHeight;
  svg.attr('viewBox', null);

  g = svg.append('g').attr('transform', `translate(${w/2}, 40)`);

  // Zoom + pan
  const zoom = d3.zoom()
    .scaleExtent([0.1, 4])
    .on('zoom', e => g.attr('transform', e.transform));
  svg.call(zoom);
  // Set initial transform
  svg.call(zoom.transform, d3.zoomIdentity.translate(w / 2, 40).scale(0.9));
}
initTree();

function renderTree(data) {
  if (!data) return;
  currentTreeData = data;

  const root = d3.hierarchy(data, d => d.children);
  const treeLayout = d3.tree().nodeSize([60, 100]);
  treeLayout(root);

  // ── Links ──
  const links = g.selectAll('.link').data(root.links(), d => d.target.data.id);
  links.enter().append('path')
    .attr('class', 'link')
    .merge(links)
    .attr('d', d3.linkVertical().x(d => d.x).y(d => d.y));
  links.exit().remove();

  // ── Nodes ──
  const nodes = g.selectAll('.node').data(root.descendants(), d => d.data.id);

  const enter = nodes.enter().append('g').attr('class', 'node');

  // Circle
  enter.append('circle');
  // Label
  enter.append('text')
    .attr('dy', -12).attr('text-anchor', 'middle');
  // VL badge
  enter.append('circle').attr('class', 'vl-badge')
    .attr('cx', 10).attr('cy', -10).attr('r', 0);

  const merged = enter.merge(nodes);
  merged.attr('transform', d => `translate(${d.x},${d.y})`);

  // Update circles
  merged.select('circle:first-child')
    .attr('r', d => Math.max(6, Math.log2(d.data.n + 1) * 5))
    .attr('fill', d => qColor(d.data.q))
    .attr('stroke', d => {
      if (d.data.vl > 0) return '#ef4444';
      if (selectedNode && d.data.id === selectedNode.id) return '#fff';
      if (d.data.puct != null) {
        const maxPuct = Math.max(...(d.parent ? d.parent.data.children.map(c => c.puct || 0) : [0]));
        if (d.data.puct === maxPuct && maxPuct > 0) return '#fbbf24';
      }
      return '#2a2d3a';
    })
    .attr('stroke-width', d => {
      if (d.data.vl > 0 || (selectedNode && d.data.id === selectedNode.id)) return 3;
      return 2;
    })
    .on('click', (event, d) => selectTreeNode(d.data))
    .on('mouseenter', (event, d) => showTooltip(event, d.data))
    .on('mouseleave', () => { tooltip.classList.remove('show'); });

  // Update labels
  merged.select('text')
    .text(d => d.data.short_id);

  // Update VL badge
  merged.select('.vl-badge')
    .attr('r', d => d.data.vl > 0 ? 5 : 0)
    .attr('fill', '#ef4444');

  nodes.exit().remove();
}

function showTooltip(event, d) {
  tooltip.innerHTML = `
    <div><strong>${d.short_id}</strong></div>
    <div>Q: ${d.q.toFixed(4)} | N: ${d.n} | VL: ${d.vl}</div>
    <div>PUCT: ${d.puct != null ? d.puct.toFixed(4) : 'root'}</div>
    <div>Depth: ${d.depth} | ${d.mutation || 'root'}</div>
  `;
  const rect = panel.getBoundingClientRect();
  tooltip.style.left = (event.clientX - rect.left + 12) + 'px';
  tooltip.style.top = (event.clientY - rect.top - 10) + 'px';
  tooltip.classList.add('show');
}

function selectTreeNode(d) {
  selectedNode = d;
  // Update info panel
  document.getElementById('selectedId').textContent = d.short_id;
  document.getElementById('nQ').textContent = d.q.toFixed(4);
  document.getElementById('nN').textContent = d.n;
  document.getElementById('nW').textContent = d.w.toFixed(4);
  document.getElementById('nVL').textContent = d.vl;
  document.getElementById('nPUCT').textContent = d.puct != null ? d.puct.toFixed(4) : 'root';
  document.getElementById('nDepth').textContent = d.depth;
  document.getElementById('nMut').textContent = d.mutation || 'root';
  document.getElementById('nKids').textContent = d.children ? d.children.length : 0;

  // UCB breakdown for children
  const container = document.getElementById('ucbBreakdown');
  if (!d.children || d.children.length === 0) {
    container.innerHTML = '<div style="color:var(--muted);font-size:0.78rem">Leaf node (no children)</div>';
  } else {
    // Sort children by PUCT descending
    const kids = [...d.children].sort((a, b) => (b.puct || 0) - (a.puct || 0));
    const maxPuct = Math.max(...kids.map(k => Math.abs(k.puct || 0)), 0.001);

    container.innerHTML = kids.map(k => {
      const qPct = Math.max(0, (k.q_component || 0) / maxPuct * 100);
      const ePct = Math.max(0, (k.exploration_component || 0) / maxPuct * 100);
      return `<div class="ucb-row">
        <span class="ucb-label" title="${k.id}">${k.short_id}</span>
        <div class="ucb-bar-wrap">
          <div class="ucb-q" style="width:${qPct}%" title="Q=${(k.q_component||0).toFixed(3)}"></div>
          <div class="ucb-e" style="width:${ePct}%" title="Explore=${(k.exploration_component||0).toFixed(3)}"></div>
        </div>
        <span class="ucb-val">${(k.puct||0).toFixed(3)}</span>
      </div>`;
    }).join('');
  }

  // Re-render to update selection highlight
  if (currentTreeData) renderTree(currentTreeData);
}

// ── Update sidebar data ──
function updateSidebar(data) {
  // Q vs N
  if (data.q_vs_n && data.q_vs_n.length > 0) {
    qnChart.data.datasets[0].data = data.q_vs_n.map(p => ({
      x: p.n, y: p.q, id: p.id,
    }));
    qnChart.data.datasets[0].backgroundColor = data.q_vs_n.map(p => qColor(p.q));
    qnChart.data.datasets[0].pointRadius = data.q_vs_n.map(p => Math.max(3, Math.log2(p.n + 1) * 2));
    qnChart.update('none');
  }

  // Sync slider positions from server (only if user isn't dragging)
  const cfg = data.tuning_config || {};
  if (!sliderDragging) {
    syncSlider('sliderUcbC', 'valUcbC', cfg.ucb_c);
    syncSlider('sliderVlN', 'valVlN', cfg.vl_n);
    syncSlider('sliderVlW', 'valVlW', cfg.vl_w);
  }
  document.getElementById('cfgBackup').textContent = cfg.backup_rule ?? '--';
  document.getElementById('cfgBranch').textContent = cfg.branch_factor ?? '--';

  // Exploration diagnostics
  const diag = data.exploration_diag || {};
  if (diag.avg_explore_ratio != null) {
    const er = diag.avg_explore_ratio;
    document.getElementById('diagExploreBar').style.width = (er * 100) + '%';
    document.getElementById('diagExploreVal').textContent = (er * 100).toFixed(1) + '%';
  }
  if (diag.normalised_entropy != null) {
    const ne = diag.normalised_entropy;
    document.getElementById('diagEntropyBar').style.width = (ne * 100) + '%';
    document.getElementById('diagEntropyVal').textContent = ne.toFixed(3);
  }
  if (diag.visit_concentration != null) {
    const vc = diag.visit_concentration;
    document.getElementById('diagConcBar').style.width = (vc * 100) + '%';
    document.getElementById('diagConcVal').textContent = (vc * 100).toFixed(1) + '%';
  }
  if (diag.recent_distinct_subtrees != null) {
    document.getElementById('diagSubtrees').textContent =
      diag.recent_distinct_subtrees + '/' + (diag.total_subtrees || 0);
  }
}

function updateTimings(timings) {
  if (!timings || timings.length === 0) return;
  const last20 = timings.slice(-20);
  timingChart.data.labels = last20.map(t => t.iteration + 1);
  timingChart.data.datasets[0].data = last20.map(t => t.select_ms || 0);
  timingChart.data.datasets[1].data = last20.map(t => t.expand_ms || 0);
  timingChart.data.datasets[2].data = last20.map(t => t.eval_ms || 0);
  timingChart.update('none');
}

function updateEventLog(events) {
  if (!events || events.length === 0) return;
  const log = document.getElementById('eventLog');
  const last30 = events.slice(-30).reverse();
  log.innerHTML = last30.map(e => {
    const shortData = Object.entries(e.data || {}).slice(0, 2).map(([k,v]) => `${k}=${typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(2)) : v}`).join(' ');
    return `<div class="event-row">
      <span class="event-type">${e.event_type}</span>
      <span class="event-node">${e.node_id}</span>
      <span class="event-data">${shortData}</span>
    </div>`;
  }).join('');
}

// ── Tuning advisor ──
function updateAdvice(advice) {
  const panel = document.getElementById('advicePanel');
  if (!advice || advice.length === 0) {
    panel.innerHTML = '<div class="advice-item info">No recommendations yet</div>';
    return;
  }
  panel.innerHTML = advice.map((a, i) => {
    const dirBadge = a.direction && a.direction !== ''
      ? `<span class="advice-direction ${a.direction}">${a.direction}${a.param ? ' ' + a.param : ''}</span>`
      : '';
    return `<div class="advice-item ${a.severity}" onclick="this.classList.toggle('expanded')">
      <div class="advice-severity ${a.severity}">${a.severity}</div>
      <div><span class="advice-short">${a.short}</span>${dirBadge}</div>
      <div class="advice-detail">${a.detail}</div>
    </div>`;
  }).join('');
}

// ── Slider tuning ──
let sliderDragging = false;
let sliderDebounce = null;

function syncSlider(sliderId, valId, serverVal) {
  if (serverVal == null) return;
  const slider = document.getElementById(sliderId);
  const valEl = document.getElementById(valId);
  slider.value = serverVal;
  valEl.textContent = Number(serverVal).toFixed(2);
}

function setupSlider(sliderId, valId, paramKey) {
  const slider = document.getElementById(sliderId);
  const valEl = document.getElementById(valId);

  slider.addEventListener('input', function() {
    sliderDragging = true;
    valEl.textContent = Number(this.value).toFixed(2);
    // Debounce the POST
    clearTimeout(sliderDebounce);
    sliderDebounce = setTimeout(() => {
      const body = {};
      body[paramKey] = parseFloat(this.value);
      fetch('/api/config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)
      }).then(r => r.json()).then(cfg => {
        console.log('Config updated:', cfg);
      }).catch(err => console.error('Config update failed:', err));
      sliderDragging = false;
    }, 200);
  });
}

setupSlider('sliderUcbC', 'valUcbC', 'ucb_c');
setupSlider('sliderVlN', 'valVlN', 'vl_n');
setupSlider('sliderVlW', 'valVlW', 'vl_w');

// Load initial config from server
fetch('/api/config')
  .then(r => r.json())
  .then(cfg => {
    syncSlider('sliderUcbC', 'valUcbC', cfg.ucb_c);
    syncSlider('sliderVlN', 'valVlN', cfg.vl_n);
    syncSlider('sliderVlW', 'valVlW', cfg.vl_w);
  })
  .catch(() => {});

// ── SSE connection ──
function connect() {
  const connDot = document.getElementById('connDot');
  const statusText = document.getElementById('statusText');
  const evtSource = new EventSource('/api/stream');

  evtSource.addEventListener('update', function(e) {
    connDot.className = 'status-dot running';
    statusText.textContent = 'Live';
    try {
      const data = JSON.parse(e.data);
      document.getElementById('iterInfo').textContent =
        `Iter ${data.iteration}/${data.total_iterations} | ${data.tree_size} nodes`;
      if (data.tree_data) renderTree(data.tree_data);
      updateSidebar(data);
      updateTimings(data.iteration_timings);
      updateEventLog(data.recent_events);
      updateAdvice(data.tuning_advice);
    } catch(err) { console.error('Parse error:', err); }
  });

  evtSource.addEventListener('ping', function() {});
  evtSource.onopen = function() {
    connDot.className = 'status-dot running';
    statusText.textContent = 'Connected';
  };
  evtSource.onerror = function() {
    connDot.className = 'status-dot disconnected';
    statusText.textContent = 'Reconnecting...';
    evtSource.close();
    setTimeout(connect, 3000);
  };
}

// Initial load
fetch('/api/state')
  .then(r => r.json())
  .then(data => {
    if (data.tree_data) renderTree(data.tree_data);
    updateSidebar(data);
    updateTimings(data.iteration_timings);
    updateEventLog(data.recent_events);
    updateAdvice(data.tuning_advice);
    document.getElementById('iterInfo').textContent =
      `Iter ${data.iteration || 0}/${data.total_iterations || 0} | ${data.tree_size || 0} nodes`;
  })
  .catch(() => {});

connect();
</script>
</body>
</html>
"""
