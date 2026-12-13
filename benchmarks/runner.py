"""Cross-platform 5-Genre Local Benchmark Runner & Paired Comparison Reporter.

Evaluates multiple agents head-to-head across 5 distinct game genres under the
exact GGA lockstep harness (`20 FPS / 4-frame grid`, fixed `GGA_SEED`):
  1. Racing    (`off_line`)
  2. Action    (`asteroid_capitalist`)
  3. Adventure (`blarglike`)
  4. Strategy  (`cavebots`)
  5. Puzzle    (`grid_2048` — synthetic 5th genre)

By default runs in strict blind mode (`--blind`), stripping `game_id`, `title`,
and `genre` from `obs.info` just like the 28 hidden Kaggle evaluation games.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import io
import json
import os
import secrets
import statistics
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "DataSet"
os.environ.setdefault("GGA_HEADLESS", "1")
for _p in (str(REPO_ROOT), str(DATASET_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gga import lockstep as ls
from gga.browser import GameBrowser, _AssetHandler
from gga.game import Game
from gga.protocol import EpisodeEnded, Observation
from gga.spec import ASSETS, GameSpec, load_games

from benchmarks.baselines import build_agent
from benchmarks.local_readers import (
    ASTEROID_PATCH_ANCHOR,
    ASTEROID_PATCH_REPLACEMENT,
    FIVE_GENRE_BENCHMARK,
    JS_READERS,
    SYNTHETIC_GAMES_DIR,
    LocalScoreTracker,
    normalize_score,
)


def _grid_2048_spec() -> GameSpec:
    return GameSpec(
        id="grid_2048",
        title="Grid 2048",
        genre="Puzzle",
        description=(
            "Slide numbered tiles on a 4x4 turn-based puzzle grid to merge matching numbers "
            "and maximize your score before no moves remain."
        ),
        controls=(
            "Press Space or click PLAY to start; use the arrow keys for one grid step per press "
            "to slide and merge tiles. When no moves remain, press R to restart."
        ),
        entry="grid_2048/index.html",
        viewport=(640, 640),
        minutes=10.0,
        scoring={"metric": "score", "direction": "maximize", "reference": 2048, "floor": 0},
        split="synthetic",
        published=False,
    )


class _BenchmarkBrowser(GameBrowser):
    """Extends GameBrowser strictly for local benchmark scoring without modifying DataSet/ on disk."""

    def __init__(self, spec: GameSpec, asset_root: Path, patched: dict[str, bytes]) -> None:
        super().__init__(spec, video_dir=None, reader=None)
        self._bench_asset_root = asset_root
        self._bench_patched = patched

    async def start(self) -> None:
        entry_file = self._bench_asset_root / self.spec.entry
        if not entry_file.is_file():
            raise FileNotFoundError(f"missing game bundle: {entry_file}")
        token = secrets.token_hex(16)
        handler = functools.partial(
            _AssetHandler,
            directory=str(self._bench_asset_root),
            patched=self._bench_patched,
            token=token,
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self._assets_server = server
        port = server.server_address[1]
        self._url = f"http://127.0.0.1:{port}/{token}/{quote(self.spec.entry)}"
        self._holding = True
        try:
            await self._launch()
        except BaseException:
            self._assets_server.shutdown()
            self._assets_server.server_close()
            raise
        finally:
            self._holding = False
        self._start_clock()


class _BenchmarkGame(Game):
    """Game harness supporting both official sample games and synthetic 5th-genre games with local score hooks."""

    def __init__(self, game_id: str) -> None:
        if game_id == "grid_2048":
            spec = _grid_2048_spec()
            asset_root = SYNTHETIC_GAMES_DIR
            patched: dict[str, bytes] = {}
        else:
            spec = load_games()[game_id]
            asset_root = ASSETS
            patched = {}
            if game_id == "asteroid_capitalist":
                rel = "Action/asteroid-capitalist/web_build/dist/app.js"
                raw = (ASSETS / rel).read_text(encoding="utf-8")
                if raw.count(ASTEROID_PATCH_ANCHOR) == 1:
                    patched[rel] = raw.replace(
                        ASTEROID_PATCH_ANCHOR, ASTEROID_PATCH_REPLACEMENT, 1
                    ).encode("utf-8")

        # Initialize Game attributes manually only when using synthetic spec, else standard path
        if game_id == "grid_2048":
            super().__init__("off_line")
            self.spec = spec
            self._browser = _BenchmarkBrowser(spec, asset_root, patched)
        else:
            super().__init__(game_id)
            if patched:
                self._browser = _BenchmarkBrowser(self.spec, asset_root, patched)

    def read_local_js_score(self, game_id: str) -> dict[str, Any] | None:
        js = JS_READERS.get(game_id)
        if not js or self._stopped:
            return None
        try:
            page = self._browser._page
            if page is None:
                return None
            return self._run(page.evaluate(js), timeout=3.0)
        except Exception:
            return None


def _strip_identifying_info(obs: Observation) -> Observation:
    """Match Kaggle's hidden-game gateway (`gga_gateway.py`): strip game_id, title, genre."""
    safe_info = {k: v for k, v in (obs.info or {}).items() if k not in ("game_id", "title", "genre")}
    return dataclasses.replace(obs, info=safe_info)


def _decode_gray_thumb(jpeg: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpeg)) as im:
        g = im.convert("L").resize((120, 75), Image.Resampling.BILINEAR)
        return np.asarray(g, dtype=np.float32) / 255.0


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return round(sorted_vals[idx], 2)


def run_single_episode(
    agent_name: str,
    game_id: str,
    max_steps: int,
    seed: int = 20260927,
    blind: bool = True,
    gemma_model: str | None = None,
    replay_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one deterministic episode for `(agent_name, game_id)` and return ground-truth scores + telemetry."""
    os.environ["GGA_SEED"] = str(seed)
    os.environ["GGA_HEADLESS"] = "1"

    meta = FIVE_GENRE_BENCHMARK[game_id]
    tracker = LocalScoreTracker(game_id)
    agent = build_agent(agent_name, gemma_model=gemma_model)

    # Set game budget slightly above max_steps * 0.2s so loop terminates cleanly on max_steps
    budget_minutes = max(0.15, (max_steps * 0.20 + 6.0) / 60.0)
    game = _BenchmarkGame(game_id)

    step_times_ms: list[float] = []
    action_errors = 0
    steps_done = 0
    last_elapsed = 0.0
    last_meta: dict[str, Any] = {}
    trace_steps: list[dict[str, Any]] = []
    t_wall0 = time.perf_counter()

    ep_replay_dir: Path | None = None
    if replay_dir is not None:
        ep_replay_dir = replay_dir / f"{agent_name}__{game_id}"
        ep_replay_dir.mkdir(parents=True, exist_ok=True)
        for old_f in ep_replay_dir.glob("frame_*.jpg"):
            old_f.unlink(missing_ok=True)

    try:
        game.initialize({"minutes": budget_minutes})
        tools = game.tools()
        vw, vh = game.spec.viewport
        for step_idx in range(1, max_steps + 1):
            if game.is_terminal():
                break
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get("remaining_s") == 0.0:
                break
            last_elapsed = float(obs.elapsed_s)

            # Update ground-truth score tracker on evaluation side (invisible to agent)
            if game_id == "cavebots":
                tracker.update_cavebots_visual(last_elapsed, _decode_gray_thumb(obs.image))
            else:
                tracker.update_from_js(game.read_local_js_score(game_id))

            agent_obs = _strip_identifying_info(obs) if blind else obs
            t0 = time.perf_counter()
            action = agent.step(agent_obs, tools)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt_ms)
            if isinstance(action.meta, dict):
                last_meta = dict(action.meta)

            verdict = game.handle_tool(action.tool, action.params)
            steps_done += 1
            ok_flag = bool(verdict.get("ok", False))
            if not ok_flag and verdict.get("error") != "episode is stopped":
                action_errors += 1

            # Extract optional slow-path rationale & scratchpad rules for UI replay inspection
            rationale = ""
            rules_snap: list[dict[str, Any]] = []
            if hasattr(agent, "slow_path"):
                sub = agent.slow_path.latest_subgoal()
                if sub is not None:
                    rationale = str(sub.rationale or "")
            if hasattr(agent, "scratchpad"):
                rules_snap = agent.scratchpad.snapshot_summary(last_elapsed)

            frame_file = f"frame_{step_idx:04d}.jpg"
            if ep_replay_dir is not None:
                # Save compact 640px-wide JPEG for smooth web UI playback
                with Image.open(io.BytesIO(obs.image)) as im:
                    rgb = im.convert("RGB")
                    if rgb.width > 640:
                        nh = max(1, int(round(rgb.height * (640 / rgb.width))))
                        rgb = rgb.resize((640, nh), Image.Resampling.BILINEAR)
                    rgb.save(ep_replay_dir / frame_file, format="JPEG", quality=78)

            trace_steps.append(
                {
                    "step": step_idx,
                    "elapsed_s": round(last_elapsed, 2),
                    "frame_file": frame_file if ep_replay_dir is not None else None,
                    "tool": action.tool,
                    "params": action.params,
                    "ok": ok_flag,
                    "error": verdict.get("error"),
                    "step_ms": round(dt_ms, 2),
                    "raw_score": round(tracker.last_raw, 2),
                    "best_score": round(tracker.best_raw, 2),
                    "state": tracker.last_state,
                    "epoch": last_meta.get("epoch", 1),
                    "s1": last_meta.get("s1", ""),
                    "archetype": last_meta.get("archetype", "-"),
                    "backend": last_meta.get("backend", agent_name),
                    "s2_mode": last_meta.get("s2_mode"),
                    "s2_ok": last_meta.get("s2_ok", 0),
                    "s2_drop": last_meta.get("s2_drop", 0),
                    "trigger": last_meta.get("trigger"),
                    "rationale": rationale,
                    "rules": rules_snap,
                }
            )

        # Final ground-truth reading before closing browser
        if game_id != "cavebots":
            tracker.update_from_js(game.read_local_js_score(game_id))
    finally:
        game.stop()
        if hasattr(agent, "close"):
            agent.close()

    wall_s = round(time.perf_counter() - t_wall0, 1)
    sorted_ms = sorted(step_times_ms)
    # Full 10-minute competition score + proportional horizon-scaled score (horizon / 600s)
    horizon_s = max(1.0, max_steps * 0.20)
    full_norm = normalize_score(tracker.best_raw, meta, scale_factor=1.0)
    scaled_norm = normalize_score(tracker.best_raw, meta, scale_factor=min(1.0, horizon_s / 600.0))

    summary_rec = {
        "agent": agent_name,
        "game_id": game_id,
        "genre": meta.genre,
        "title": meta.title,
        "metric_name": meta.metric_name,
        "viewport": [vw, vh],
        "steps": steps_done,
        "game_elapsed_s": round(last_elapsed, 2),
        "wall_s": wall_s,
        "raw_best": round(tracker.best_raw, 2),
        "human_ref_10m": meta.reference,
        "norm_score_10m": round(full_norm, 4),
        "norm_score_horizon": round(scaled_norm, 4),
        "action_errors": action_errors,
        "step_ms_p50": _percentile(sorted_ms, 0.50),
        "step_ms_p95": _percentile(sorted_ms, 0.95),
        "step_ms_p99": _percentile(sorted_ms, 0.99),
        "state": tracker.last_state,
        "archetype": last_meta.get("archetype", "-"),
        "backend": last_meta.get("backend", agent_name),
        "s2_ok": last_meta.get("s2_ok", 0),
        "s2_drop": last_meta.get("s2_drop", 0),
        "replay_key": f"{agent_name}__{game_id}" if ep_replay_dir is not None else None,
    }

    if ep_replay_dir is not None:
        (ep_replay_dir / "trace.json").write_text(
            json.dumps({"summary": summary_rec, "steps": trace_steps}, indent=2),
            encoding="utf-8",
        )

    return summary_rec


def render_markdown_report(records: list[dict[str, Any]], max_steps: int, seed: int) -> str:
    horizon_s = round(max_steps * 0.20, 1)
    agents = list(dict.fromkeys(r["agent"] for r in records))
    games = list(dict.fromkeys(r["game_id"] for r in records))

    lines = [
        "# GGA 5-Genre Multi-Agent Benchmark Report",
        "",
        f"- **Horizon per game**: `{max_steps}` decision steps (`{horizon_s} s` of game time @ 20 FPS, fixed `GGA_SEED={seed}`)",
        "- **Evaluation Protocol**: Strict blind zero-shot (`game_id`, `title`, and `genre` stripped from `obs.info`)",
        "- **Scoring**: Exact live game metrics normalized against official Human Reference (`games.json`). Both **Horizon-Scaled `[0, 1]`** (adjusted for local episode duration) and **Raw Game Metric** are reported.",
        "",
        "## 1. Overall Agent Leaderboard (Mean Across All 5 Genres)",
        "",
        "| Agent | Mean Horizon Score `[0, 1]` | Mean 10m Raw Norm `[0, 1]` | Total Refusals | Mean p95 `step()` ms | SLA (`<130 ms`) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: |",
    ]

    agent_summaries: list[tuple[float, str, str]] = []
    for ag in agents:
        rows = [r for r in records if r["agent"] == ag]
        mean_h = statistics.fmean(r["norm_score_horizon"] for r in rows)
        mean_10 = statistics.fmean(r["norm_score_10m"] for r in rows)
        tot_err = sum(r["action_errors"] for r in rows)
        mean_p95 = statistics.fmean(r["step_ms_p95"] for r in rows)
        sla = "PASS" if mean_p95 < 130.0 and tot_err == 0 else "WARN"
        row_md = f"| `{ag}` | **{mean_h:.4f}** | {mean_10:.4f} | {tot_err} | {mean_p95:.1f} ms | {sla} |"
        agent_summaries.append((mean_h, ag, row_md))

    for _, _, row_md in sorted(agent_summaries, key=lambda x: x[0], reverse=True):
        lines.append(row_md)

    lines.extend(
        [
            "",
            "## 2. Per-Genre Breakdown (Raw Score & Horizon-Normalized `[0, 1]`)",
            "",
            "| Genre | Game | Metric (10m Ref) | " + " | ".join(f"`{a}`" for a in agents) + " |",
            "| :--- | :--- | :--- | " + " | ".join("---:" for _ in agents) + " |",
        ]
    )
    by_key = {(r["agent"], r["game_id"]): r for r in records}
    for gid in games:
        m = FIVE_GENRE_BENCHMARK[gid]
        cells = []
        for ag in agents:
            r = by_key.get((ag, gid))
            if r is None:
                cells.append("-")
            else:
                cells.append(f"{r['raw_best']:g} (`{r['norm_score_horizon']:.3f}`)")
        lines.append(f"| {m.genre} | `{gid}` | {m.metric_name} ({m.reference:g}) | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 3. Detailed Telemetry per Run",
            "",
            "| Agent | Game | Genre | Raw Best | Horizon `[0,1]` | p50 ms | p95 ms | Refusals | Zero-Shot Archetype | S2 Ok/Drop |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for r in records:
        lines.append(
            f"| `{r['agent']}` | `{r['game_id']}` | {r['genre']} | {r['raw_best']:g} | "
            f"{r['norm_score_horizon']:.3f} | {r['step_ms_p50']:.1f} | {r['step_ms_p95']:.1f} | "
            f"{r['action_errors']} | `{r['archetype']}` | {r['s2_ok']}/{r['s2_drop']} |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark_suite(
    agents: list[str],
    games: list[str],
    max_steps: int = 20,
    seed: int = 20260927,
    blind: bool = True,
    gemma_model: str | None = None,
    out_dir: Path | None = None,
    save_replays: bool = True,
    merge_existing: bool = True,
) -> dict[str, Any]:
    out = out_dir or (REPO_ROOT / "benchmarks" / "results")
    out.mkdir(parents=True, exist_ok=True)
    replay_root = (out / "replays") if save_replays else None

    # Optionally merge into existing latest_benchmark.json so incremental runs build up the full matrix!
    existing_map: dict[tuple[str, str], dict[str, Any]] = {}
    latest_json = out / "latest_benchmark.json"
    if merge_existing and latest_json.is_file():
        try:
            prev = json.loads(latest_json.read_text(encoding="utf-8"))
            for row in prev.get("records") or []:
                existing_map[(row["agent"], row["game_id"])] = row
        except Exception:
            pass

    total = len(agents) * len(games)
    idx = 0
    for game_id in games:
        for agent_name in agents:
            idx += 1
            print(f"[{idx}/{total}] game={game_id:20s} agent={agent_name:15s} steps={max_steps} ...", flush=True)
            rec = run_single_episode(
                agent_name=agent_name,
                game_id=game_id,
                max_steps=max_steps,
                seed=seed,
                blind=blind,
                gemma_model=gemma_model,
                replay_dir=replay_root,
            )
            existing_map[(agent_name, game_id)] = rec
            print(
                f"    -> raw={rec['raw_best']:g} ({rec['metric_name']}) | horizon={rec['norm_score_horizon']:.3f} "
                f"| p95={rec['step_ms_p95']:.1f}ms | err={rec['action_errors']} | wall={rec['wall_s']}s",
                flush=True,
            )

            # Flush incrementally after EVERY episode so the live dashboard updates in real time!
            cur_records = list(existing_map.values())
            md = render_markdown_report(cur_records, max_steps=max_steps, seed=seed)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            (out / "latest_benchmark.md").write_text(md, encoding="utf-8")
            payload = {"timestamp": stamp, "max_steps": max_steps, "seed": seed, "blind": blind, "records": cur_records}
            latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    records = list(existing_map.values())
    md = render_markdown_report(records, max_steps=max_steps, seed=seed)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / f"benchmark_{stamp}.md").write_text(md, encoding="utf-8")
    return {"timestamp": stamp, "max_steps": max_steps, "seed": seed, "blind": blind, "records": records}


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Genre Multi-Agent Benchmark Suite for GGA")
    ap.add_argument(
        "--agents",
        default="idle,random,kaggle_starter,gga_cpu",
        help="Comma-separated agents: idle,random,kaggle_starter,gga_cpu,gga_gemma4",
    )
    ap.add_argument(
        "--games",
        default="off_line,asteroid_capitalist,blarglike,cavebots,grid_2048",
        help="Comma-separated games across the 5 genres",
    )
    ap.add_argument("--steps", type=int, default=20, help="Decision steps per episode (20 steps = 4.0s game time)")
    ap.add_argument("--seed", type=int, default=20260927, help="Deterministic GGA_SEED")
    ap.add_argument("--model", default=None, help="Override Gemma 4 model ID for gga_gemma4")
    ap.add_argument("--no-blind", action="store_true", help="Keep game_id/title/genre in obs.info")
    args = ap.parse_args()

    agent_list = [a.strip() for a in args.agents.split(",") if a.strip()]
    game_list = [g.strip() for g in args.games.split(",") if g.strip()]
    run_benchmark_suite(
        agents=agent_list,
        games=game_list,
        max_steps=args.steps,
        seed=args.seed,
        blind=not args.no_blind,
        gemma_model=args.model,
    )
    print("\nSaved benchmark report -> benchmarks/results/latest_benchmark.md")


if __name__ == "__main__":
    main()
