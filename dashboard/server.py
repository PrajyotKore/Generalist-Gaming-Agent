"""Zero-dependency local HTTP server for the GGA Performance & Replay Dashboard.

Launch locally:
    C:\\Users\\pakor\\miniconda3\\python.exe -m dashboard.server --port 8765

Serves:
  - Interactive SPA at http://127.0.0.1:8765
  - Live benchmark leaderboard & 5-genre metrics (/api/overview)
  - Step-by-step replay traces & JPEG frames (/api/replay/<key>, /api/frame/<key>/<file>)
  - One-click Benchmark Runner, FMEA Guardrail Test Runner, and Gemma 4 Live Probe
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import unittest
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "DataSet"
STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
REPLAYS_DIR = RESULTS_DIR / "replays"

for _p in (str(REPO_ROOT), str(DATASET_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.local_readers import FIVE_GENRE_BENCHMARK
from gga_agent.config import AgentConfig, _load_dotenv_if_present


class _JobManager:
    """Tracks one background benchmark / probe subprocess and streams stdout to the UI."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.running: bool = False
        self.kind: str = "idle"
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.exit_code: int | None = None
        self.logs: deque[str] = deque(maxlen=250)
        self._proc: subprocess.Popen | None = None
        self.last_fmea: dict[str, Any] | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = None
            if self.started_at is not None:
                end = self.finished_at if self.finished_at is not None else time.time()
                elapsed = round(max(0.0, end - self.started_at), 1)
            return {
                "running": self.running,
                "kind": self.kind,
                "elapsed_s": elapsed,
                "exit_code": self.exit_code,
                "logs": list(self.logs),
                "last_fmea": self.last_fmea,
            }

    def start_subprocess(self, kind: str, cmd: list[str]) -> tuple[bool, str]:
        with self._lock:
            if self.running:
                return False, f"A job ({self.kind}) is already running; stop it first or wait for completion."
            self.running = True
            self.kind = kind
            self.started_at = time.time()
            self.finished_at = None
            self.exit_code = None
            self.logs.clear()
            self.logs.append(f"$ {' '.join(cmd)}")

            env = dict(os.environ)
            env["GGA_HEADLESS"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{DATASET_ROOT}"

            self._proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

        threading.Thread(target=self._pump_logs, daemon=True).start()
        return True, "started"

    def _pump_logs(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                with self._lock:
                    self.logs.append(line.rstrip("\r\n"))
            rc = proc.wait()
        except Exception as exc:
            with self._lock:
                self.logs.append(f"[dashboard error] {exc}")
            rc = -1
        with self._lock:
            self.exit_code = rc
            self.finished_at = time.time()
            self.running = False
            self._proc = None

    def stop_current(self) -> bool:
        with self._lock:
            if self._proc is not None and self.running:
                try:
                    self._proc.terminate()
                    self.logs.append("[dashboard] Termination requested by user.")
                    return True
                except Exception:
                    return False
            return False

    def run_fmea_sync(self) -> dict[str, Any]:
        """Run all 8 deterministic FMEA & protocol unit tests in-process (~2 s)."""
        from tests.test_architecture_fmea import TestGGAArchitectureFMEA

        loader = unittest.defaultTestLoader
        names = loader.getTestCaseNames(TestGGAArchitectureFMEA)
        items: list[dict[str, Any]] = []
        t_all = time.perf_counter()
        passed = 0

        for name in names:
            suite = unittest.TestSuite([TestGGAArchitectureFMEA(name)])
            res = unittest.TestResult()
            t0 = time.perf_counter()
            suite.run(res)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            ok = res.wasSuccessful()
            if ok:
                passed += 1
            err_msg = ""
            if res.failures:
                err_msg = res.failures[0][1][-300:]
            elif res.errors:
                err_msg = res.errors[0][1][-300:]
            items.append({"name": name, "ok": ok, "ms": dt_ms, "error": err_msg})

        summary = {
            "total": len(items),
            "passed": passed,
            "all_ok": passed == len(items),
            "total_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
            "ran_at": time.strftime("%H:%M:%S"),
            "tests": items,
        }
        with self._lock:
            self.last_fmea = summary
        return summary


JOBS = _JobManager()

_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _load_overview() -> dict[str, Any]:
    _load_dotenv_if_present()
    cfg = AgentConfig()
    bench_path = RESULTS_DIR / "latest_benchmark.json"
    benchmark: dict[str, Any] = {"timestamp": None, "max_steps": 18, "seed": 20260927, "records": []}
    if bench_path.is_file():
        try:
            benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Merge any completed replay traces into benchmark records so parallel/partial runs never vanish
    merged_records: dict[tuple[str, str], dict[str, Any]] = {}
    for row in benchmark.get("records") or []:
        if isinstance(row, dict) and "agent" in row and "game_id" in row:
            merged_records[(row["agent"], row["game_id"])] = row

    replays: list[dict[str, Any]] = []
    if REPLAYS_DIR.is_dir():
        for trace_file in sorted(REPLAYS_DIR.glob("*/trace.json")):
            try:
                data = json.loads(trace_file.read_text(encoding="utf-8"))
                sm = data.get("summary") or {}
                if "agent" in sm and "game_id" in sm:
                    merged_records.setdefault((sm["agent"], sm["game_id"]), sm)
                replays.append(
                    {
                        "key": trace_file.parent.name,
                        "agent": sm.get("agent", "?"),
                        "game_id": sm.get("game_id", "?"),
                        "genre": sm.get("genre", "?"),
                        "title": sm.get("title", sm.get("game_id", "?")),
                        "raw_best": sm.get("raw_best", 0),
                        "norm_score_horizon": sm.get("norm_score_horizon", 0),
                        "steps": len(data.get("steps") or []),
                        "p95_ms": sm.get("step_ms_p95", 0),
                        "action_errors": sm.get("action_errors", 0),
                    }
                )
            except Exception:
                continue
    benchmark["records"] = list(merged_records.values())

    games = [
        {
            "game_id": m.game_id,
            "title": m.title,
            "genre": m.genre,
            "reference": m.reference,
            "floor": m.floor,
            "metric_name": m.metric_name,
            "is_synthetic": m.is_synthetic,
        }
        for m in FIVE_GENRE_BENCHMARK.values()
    ]

    return {
        "games": games,
        "agents": ["idle", "random", "kaggle_starter", "gga_cpu", "gga_gemma4"],
        "has_gemma_key": bool(cfg.gemini_api_key),
        "gemma_model": cfg.gemma_api_model,
        "benchmark": benchmark,
        "replays": replays,
        "job": JOBS.snapshot(),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_000_000:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def do_GET(self) -> None:
        path = unquote(urlsplit(self.path).path)
        if path in ("/", "/index.html"):
            html_file = STATIC_DIR / "index.html"
            if not html_file.is_file():
                self._send_json({"error": "index.html missing"}, status=404)
                return
            self._send_bytes(html_file.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/overview":
            self._send_json(_load_overview())
            return

        if path == "/api/job":
            self._send_json(JOBS.snapshot())
            return

        if path.startswith("/api/replay/"):
            key = path.removeprefix("/api/replay/").strip("/")
            if not _SAFE_KEY_RE.match(key):
                self._send_json({"error": "invalid replay key"}, status=400)
                return
            trace_path = REPLAYS_DIR / key / "trace.json"
            if not trace_path.is_file():
                self._send_json({"error": "replay not found"}, status=404)
                return
            self._send_bytes(trace_path.read_bytes(), "application/json; charset=utf-8")
            return

        if path.startswith("/api/frame/"):
            parts = path.removeprefix("/api/frame/").strip("/").split("/")
            if len(parts) != 2 or not all(_SAFE_KEY_RE.match(p) for p in parts):
                self._send_json({"error": "invalid frame path"}, status=400)
                return
            frame_path = REPLAYS_DIR / parts[0] / parts[1]
            if not frame_path.is_file():
                self._send_json({"error": "frame not found"}, status=404)
                return
            self._send_bytes(frame_path.read_bytes(), "image/jpeg")
            return

        self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = unquote(urlsplit(self.path).path)
        body = self._read_json_body()

        if path == "/api/run-fmea":
            result = JOBS.run_fmea_sync()
            self._send_json(result)
            return

        if path == "/api/stop-job":
            stopped = JOBS.stop_current()
            self._send_json({"stopped": stopped})
            return

        if path == "/api/probe-gemma":
            model = str(body.get("model") or "").strip()
            cmd = [sys.executable, str(REPO_ROOT / "scripts" / "test_gemma4_api.py")]
            if model and _SAFE_KEY_RE.match(model):
                cmd.extend(["--model", model])
            ok, msg = JOBS.start_subprocess("gemma4_probe", cmd)
            self._send_json({"ok": ok, "message": msg}, status=200 if ok else 409)
            return

        if path == "/api/run-benchmark":
            valid_agents = {"idle", "random", "kaggle_starter", "gga_cpu", "gga_gemma4"}
            valid_games = set(FIVE_GENRE_BENCHMARK.keys())
            agents = [a for a in (body.get("agents") or ["kaggle_starter", "gga_cpu"]) if a in valid_agents]
            games = [g for g in (body.get("games") or ["off_line", "grid_2048"]) if g in valid_games]
            steps = max(4, min(120, int(body.get("steps") or 12)))
            model = str(body.get("model") or "").strip()
            if not agents or not games:
                self._send_json({"ok": False, "message": "Select at least one agent and one game."}, status=400)
                return
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.runner",
                "--agents",
                ",".join(agents),
                "--games",
                ",".join(games),
                "--steps",
                str(steps),
            ]
            if model and _SAFE_KEY_RE.match(model):
                cmd.extend(["--model", model])
            ok, msg = JOBS.start_subprocess("benchmark", cmd)
            self._send_json({"ok": ok, "message": msg}, status=200 if ok else 409)
            return

        self._send_json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description="GGA Performance & Replay Web Dashboard")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="HTTP port (default 8765)")
    args = ap.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"[GGA Dashboard] Running at http://{args.host}:{args.port}", flush=True)
    print("[GGA Dashboard] Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[GGA Dashboard] Shutting down.")
    finally:
        JOBS.stop_current()
        server.server_close()


if __name__ == "__main__":
    main()
