"""Test Gemma 4 API (System 2 Planner + Async Failure Critic) locally on real game frames.

Usage:
    1. Put GEMINI_API_KEY=... in H:\\Generalist-Gaming-Agent\\.env (or set $env:GEMINI_API_KEY)
    2. Run single-shot multimodal System 2 + Critic test (<3 s, no browser needed):
         python scripts\\test_gemma4_api.py
    3. Or run a live headless game with System 1 (CPU ~25 ms) + Gemma 4 API (async System 2):
         python scripts\\test_gemma4_api.py --live --game off_line --steps 15
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "DataSet"
for p in (str(REPO_ROOT), str(DATASET_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("GGA_HEADLESS", "1")

from gga_agent.agent import Agent
from gga_agent.brief_parser import parse_brief
from gga_agent.config import AgentConfig
from gga_agent.guardrails import FailureEvent, TickRecord, extract_frame_features
from gga_agent.scratchpad import BoundedFailureScratchpad
from gga_agent.slow_path import FailureCriticJob, GemmaAPISlowBackend, HeuristicCVSlowBackend, System2PlanJob


def _load_or_make_game_frame() -> bytes:
    saved = REPO_ROOT / "runs" / "dbg12.jpg"
    if saved.is_file():
        return saved.read_bytes()
    im = Image.new("RGB", (640, 640), (255, 222, 173))
    d = ImageDraw.Draw(im)
    d.rectangle((317, 64, 323, 576), fill=(140, 205, 50))
    d.rectangle((295, 360, 330, 395), fill=(255, 140, 0))
    d.rectangle((220, 390, 238, 408), fill=(30, 144, 255))
    d.rectangle((304, 470, 336, 502), fill=(30, 144, 255))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def run_api_probe(cfg: AgentConfig) -> int:
    if not cfg.gemini_api_key:
        print(
            "[ERROR] GEMINI_API_KEY is not set!\n"
            "  1. Get a free API key from https://aistudio.google.com/apikey\n"
            "  2. Create H:\\Generalist-Gaming-Agent\\.env with:\n"
            "       GEMINI_API_KEY=AIza...\n"
            "     (or in PowerShell: $env:GEMINI_API_KEY='AIza...')\n"
            "  3. Re-run: python scripts\\test_gemma4_api.py"
        )
        return 1

    print(f"[Gemma 4 Probe] Model    : {cfg.gemma_api_model}")
    print(f"[Gemma 4 Probe] Endpoint : {cfg.gemini_api_base}/models/{cfg.gemma_api_model}:generateContent")

    games = json.loads((DATASET_ROOT / "games.json").read_text(encoding="utf-8"))["games"]
    off = games["off_line"]
    profile = parse_brief(off["description"], off["controls"])

    raw_jpg = _load_or_make_game_frame()
    feat = extract_frame_features(raw_jpg, None, 640, 640, cfg)
    rec = TickRecord(
        turn=12,
        elapsed_s=2.4,
        epoch_id=3,
        playfield_dhash=feat.playfield_dhash,
        full_dhash=feat.full_dhash,
        pixel_delta=0.012,
        hud_delta=0.009,
        action_tool="sequence",
        action_params={"steps": [{"keys": ["ArrowUp"], "duration_ms": 90}]},
        thumb_rgb=feat.thumb_rgb,
        lowres_jpeg=feat.lowres_jpeg,
    )

    backend = GemmaAPISlowBackend(cfg, fallback=HeuristicCVSlowBackend(cfg))

    # 1. Test System 2 Multimodal Planning
    plan_job = System2PlanJob(
        game_index=1,
        epoch_id=3,
        elapsed_s=2.4,
        viewport_w=640,
        viewport_h=640,
        in_start_or_menu=False,
        macro_loop_count=0,
        hud_progress_total=2,
        ui_buttons=feat.ui_buttons,
        profile=profile,
        mini_clip=[rec],
        active_rules=[],
    )
    t0 = time.perf_counter()
    subgoal = backend.plan(plan_job)
    dt_plan = (time.perf_counter() - t0) * 1000.0
    if backend.last_error or subgoal.backend_source == "heuristic_cv":
        print(f"[Gemma 4 System 2] API Error -> {backend.last_error}")
        return 1

    print(f"\n[Gemma 4 System 2] SUCCESS in {dt_plan:.0f} ms!")
    print(f"  backend_source : {subgoal.backend_source}")
    print(f"  mode           : {subgoal.mode}")
    print(f"  target_xy      : {subgoal.target_xy}")
    print(f"  preferred_keys : {subgoal.preferred_keys}")
    print(f"  avoid_keys     : {subgoal.avoid_keys}")
    print(f"  rationale      : {subgoal.rationale}")

    # 2. Test Async Failure Critic Multimodal Root-Cause Rule
    pad = BoundedFailureScratchpad(cfg)
    ev = FailureEvent(
        kind="MENU_RETURN",
        reason="screen returned to title/death state after active play",
        epoch_id=4,
        elapsed_s=2.6,
        context_dhash=feat.playfield_dhash,
        mini_clip=[rec],
    )
    critic_job = FailureCriticJob(
        game_index=1,
        epoch_id=4,
        viewport_w=640,
        viewport_h=640,
        profile=profile,
        event=ev,
    )
    t1 = time.perf_counter()
    crit_res = backend.critique(critic_job, pad)
    dt_crit = (time.perf_counter() - t1) * 1000.0
    print(f"\n[Gemma 4 Failure Critic] SUCCESS in {dt_crit:.0f} ms!")
    print(f"  result         : {crit_res}")
    print(f"  scratchpad     : {json.dumps(pad.snapshot_summary(2.6), indent=2)}")
    return 0


def run_live_game(cfg: AgentConfig, game_id: str, max_steps: int) -> int:
    from gga.game import Game

    cfg.slow_backend = "gemma_api"
    agent = Agent(cfg)
    print(f"\n[Live Gemma 4 Run] game={game_id} | active slow backend={agent.slow_path.backend_name}")
    g = Game(game_id)
    try:
        g.initialize({"minutes": 0.4})
        tools = g.tools()
        for step_idx in range(1, max_steps + 1):
            if g.is_terminal():
                break
            obs = g.get_observation()
            if obs.info.get("remaining_s") == 0.0:
                break
            t0 = time.perf_counter()
            act = agent.step(obs, tools)
            step_ms = (time.perf_counter() - t0) * 1000.0
            verdict = g.handle_tool(act.tool, act.params)
            sub = agent.slow_path.latest_subgoal()
            rat = f" | rationale={sub.rationale[:55]!r}" if sub is not None else ""
            print(
                f"  step={step_idx:02d} t={obs.elapsed_s:4.1f}s tool={act.tool:10s} "
                f"step_ms={step_ms:5.1f}ms ok={verdict.get('ok')} "
                f"s2_ok={act.meta.get('s2_ok')} s2_drop={act.meta.get('s2_drop')} "
                f"s2_mode={act.meta.get('s2_mode')}{rat}"
            )
    finally:
        g.stop()
        agent.close()
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Test Gemma 4 multimodal API with GGA Dual-System Agent")
    ap.add_argument("--model", default=None, help="Override model ID (e.g. gemma-4-26b-a4b-it or gemma-4-31b-it)")
    ap.add_argument("--live", action="store_true", help="Also run a live headless game episode")
    ap.add_argument("--game", default="off_line", help="Sample game ID for --live")
    ap.add_argument("--steps", type=int, default=12, help="Number of steps for --live")
    args = ap.parse_args()

    cfg = AgentConfig(slow_backend="gemma_api")
    if args.model:
        cfg.gemma_api_model = args.model

    if args.live:
        if not cfg.gemini_api_key:
            sys.exit(run_api_probe(cfg))
        sys.exit(run_live_game(cfg, args.game, args.steps))

    sys.exit(run_api_probe(cfg))


if __name__ == "__main__":
    main()
