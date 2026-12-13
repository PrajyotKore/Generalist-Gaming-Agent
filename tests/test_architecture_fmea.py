"""Deterministic unit & integration verification for GGA v1.0 Architecture & FMEA Guardrails.

Verifies without requiring a GPU or LLM:
1. Zero-shot brief parser accuracy across all 4 sample game genres (with game_id stripped)
2. FMEA-1: Epoch-guarded Ghost Command rejection under simulated slow-path latency
3. FMEA-2: Memory Poisoning prevention (1-strike hypothesis -> 2-strike hard guardrail -> TTL decay)
4. FMEA-3: Reflex sequence length cap, skip continuation, and ROI hazard preemption
5. FMEA-4: Perceptual-hash global exploration loop detection across alternating rooms
6. FMEA-5 & API v1.3: Multi-game sequential resets, reload handling, schema validation, and
   Hearth gRPC JSON serialization compliance.
"""
from __future__ import annotations

import io
import json
import sys
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "DataSet"
for p in (str(REPO_ROOT), str(DATASET_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gga.agent_worker import _action_reply as _worker_action_reply
from gga.protocol import Observation, tools as make_tools, validate

from gga_agent.agent import Agent
from gga_agent.brief_parser import parse_brief
from gga_agent.config import AgentConfig
from gga_agent.scratchpad import BoundedFailureScratchpad


def make_synthetic_jpeg(
    width: int = 640,
    height: int = 640,
    bg: tuple[int, int, int] = (255, 222, 173),
    rects: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]] | None = None,
) -> bytes:
    """Create a synthetic RGB JPEG frame in memory for deterministic vision/FMEA tests."""
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    for box, color in rects or []:
        draw.rectangle(box, fill=color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class TestGGAArchitectureFMEA(unittest.TestCase):
    def test_01_zero_shot_brief_parser_all_genres(self) -> None:
        games_data = json.loads((DATASET_ROOT / "games.json").read_text(encoding="utf-8"))["games"]

        # 1. Off Line (Racing / Reflex Dodger) — pass ONLY description & controls!
        p_off = parse_brief(games_data["off_line"]["description"], games_data["off_line"]["controls"])
        self.assertEqual(p_off.archetype, "REFLEX_STEER")
        self.assertIn("Space", p_off.start_triggers)
        self.assertIn("green", p_off.stay_colors)
        self.assertIn("blue", p_off.collect_colors)
        self.assertIn("orange", p_off.avoid_colors)
        self.assertTrue(p_off.centered_square_playfield)

        # 2. Asteroid Capitalist (Twin-Stick Shooter)
        p_ast = parse_brief(
            games_data["asteroid_capitalist"]["description"],
            games_data["asteroid_capitalist"]["controls"],
        )
        self.assertEqual(p_ast.archetype, "TWIN_STICK_SHOOTER")
        self.assertTrue(p_ast.mouse_aim)
        self.assertTrue(p_ast.hold_left_fire)
        self.assertIn("click_button", p_ast.start_triggers)

        # 3. Blarglike (Turn-Based Grid Roguelike)
        p_blg = parse_brief(games_data["blarglike"]["description"], games_data["blarglike"]["controls"])
        self.assertEqual(p_blg.archetype, "TURN_BASED_GRID")
        self.assertTrue(p_blg.is_turn_based)
        self.assertTrue(p_blg.wait_for_animation)
        self.assertEqual(p_blg.restart_triggers[0], "r")

        # 4. Cavebots (Pointer + Hotkey Strategy)
        p_cav = parse_brief(games_data["cavebots"]["description"], games_data["cavebots"]["controls"])
        self.assertEqual(p_cav.archetype, "POINTER_STRATEGY")
        self.assertEqual(p_cav.action_hotkeys, ("q", "w", "e", "r"))
        self.assertTrue(p_cav.avoid_window_edges)

    def test_02_fmea1_ghost_command_epoch_rejection_non_blocking(self) -> None:
        cfg = AgentConfig(
            slow_backend="heuristic_cv",
            simulated_slow_latency_s=0.35,  # 350 ms background slow-path latency
        )
        agent = Agent(cfg)
        try:
            t_specs = make_tools(640, 640)
            frame_dark = make_synthetic_jpeg(640, 640, bg=(15, 15, 20))
            frame_bright = make_synthetic_jpeg(
                640, 640, bg=(240, 240, 235), rects=[((100, 100, 500, 500), (220, 40, 40))]
            )
            info = {
                "description": "Dodge hazards and survive.",
                "controls": "Press Space to start; use arrow keys to steer.",
                "width": 640,
                "height": 640,
                "remaining_s": 599.0,
            }

            # Turn 1 launches async System 2 plan for epoch_id=2; step() must NOT wait 350 ms!
            t0 = time.perf_counter()
            act1 = agent.step(Observation(image=frame_dark, elapsed_s=0.2, info=info), t_specs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 110.0, f"step() blocked on slow path: {dt_ms:.1f} ms")
            epoch_turn1 = act1.meta["epoch"]

            # Turn 2 + Turn 3 (scene cut -> increments epoch_id while slow job from epoch_turn1 is asleep!)
            agent.step(Observation(image=frame_dark, elapsed_s=0.4, info=info, last_action={"ok": True}), t_specs)
            act3 = agent.step(
                Observation(image=frame_bright, elapsed_s=0.6, info=info, last_action={"ok": True}),
                t_specs,
            )
            self.assertGreater(act3.meta["epoch"], epoch_turn1)

            # Wait for the 350 ms background job from epoch_turn1 to complete and verify it was dropped!
            time.sleep(0.45)
            self.assertGreaterEqual(agent.slow_path.plans_discarded_stale, 1)
            sub = agent.slow_path.latest_subgoal()
            if sub is not None:
                self.assertNotEqual(sub.epoch_id, epoch_turn1)
        finally:
            agent.close()

    def test_03_fmea2_memory_poisoning_strikes_and_ttl(self) -> None:
        cfg = AgentConfig(scratchpad_max_rules=5, scratchpad_ttl_s=120.0, hard_guardrail_strikes=2)
        pad = BoundedFailureScratchpad(cfg)

        # 1st strike = hypothesis only (soft penalty, NOT hard blocked)
        pad.upsert_rule("death:jump", "Died right after jump", now_elapsed_s=10.0, avoid_key="Space", context_dhash=0xABCD)
        hard, penalty = pad.key_penalty("Space", current_dhash=0xABCD, now_elapsed_s=12.0)
        self.assertFalse(hard, "Single strike must not permanently ban a key (Memory Poisoning)")
        self.assertGreater(penalty, 0.0)

        # 2nd strike = escalates to hard guardrail
        pad.upsert_rule("death:jump", "Died again right after jump", now_elapsed_s=20.0, avoid_key="Space", context_dhash=0xABCD)
        hard2, _ = pad.key_penalty("Space", current_dhash=0xABCD, now_elapsed_s=22.0)
        self.assertTrue(hard2, "Second strike must escalate to hard guardrail")

        # After TTL expires (20.0 + 125.0 > 120.0), rule decays cleanly
        hard_after_ttl, pen_after_ttl = pad.key_penalty("Space", current_dhash=0xABCD, now_elapsed_s=145.0)
        self.assertFalse(hard_after_ttl)
        self.assertEqual(pen_after_ttl, 0.0)

        # Bounded capacity <= 5
        for i in range(10):
            pad.upsert_rule(f"rule_{i}", f"cause {i}", now_elapsed_s=150.0 + i, avoid_key="ArrowUp")
        self.assertLessEqual(len(pad), 5)

    def test_04_fmea3_reflex_sequence_preemption_on_hazard(self) -> None:
        cfg = AgentConfig(slow_backend="heuristic_cv")
        agent = Agent(cfg)
        try:
            t_specs = make_tools(640, 640)
            info = {
                "description": "Stay on the green line to preserve health, collect blue healing squares, and avoid orange squares.",
                "controls": "Press Space to start; use the arrow keys to steer. The playfield is the square in the centre of the frame.",
                "width": 640,
                "height": 640,
                "remaining_s": 590.0,
            }
            # Title screen -> Gameplay screen (clear green line)
            title_jpg = make_synthetic_jpeg(640, 640, bg=(20, 40, 90))
            clear_play_jpg = make_synthetic_jpeg(
                640,
                640,
                bg=(255, 222, 173),
                rects=[
                    ((317, 64, 323, 576), (140, 205, 50)),   # green line at center
                    ((304, 440, 336, 472), (30, 144, 255)),  # blue player on line
                ],
            )
            # Hazard frame: big orange square right on top of player ROI!
            hazard_jpg = make_synthetic_jpeg(
                640,
                640,
                bg=(255, 222, 173),
                rects=[
                    ((317, 64, 323, 576), (140, 205, 50)),
                    ((300, 400, 340, 445), (255, 140, 0)),   # imminent orange hazard!
                    ((304, 445, 336, 477), (30, 144, 255)),
                ],
            )

            agent.step(Observation(image=title_jpg, elapsed_s=0.2, info=info), t_specs)
            for _t in (0.6, 0.7, 0.75):
                agent.step(Observation(image=clear_play_jpg, elapsed_s=_t, info=info, last_action={"ok": True}), t_specs)

            # With active program_left_s=0.25 and NO hazard, System 1 replies skip
            act_clear = agent.step(
                Observation(
                    image=clear_play_jpg,
                    elapsed_s=0.8,
                    info=info,
                    program_left_s=0.25,
                    last_action={"ok": True},
                ),
                t_specs,
            )
            self.assertEqual(act_clear.tool, "skip")

            # When orange hazard enters ROI while program_left_s=0.25, System 1 PREEMPTS immediately!
            act_hazard = agent.step(
                Observation(
                    image=hazard_jpg,
                    elapsed_s=1.0,
                    info=info,
                    program_left_s=0.25,
                    last_action={"ok": True},
                ),
                t_specs,
            )
            self.assertNotEqual(act_hazard.tool, "skip")
            self.assertGreaterEqual(agent.system1.preemptions, 1)
            if act_hazard.tool == "sequence":
                self.assertLessEqual(len(act_hazard.params["steps"]), cfg.reflex_max_seq_steps)
        finally:
            agent.close()

    def test_05_fmea4_phash_global_exploration_loop_detection(self) -> None:
        cfg = AgentConfig(slow_backend="heuristic_cv")
        agent = Agent(cfg)
        try:
            t_specs = make_tools(640, 480)
            info = {"description": "Explore the maze.", "controls": "Use arrow keys.", "width": 640, "height": 480}
            room_a = make_synthetic_jpeg(
                640, 480, bg=(40, 40, 40), rects=[((80, 100, 260, 360), (200, 180, 60))]
            )
            room_b = make_synthetic_jpeg(
                640, 480, bg=(45, 45, 50), rects=[((360, 120, 560, 380), (60, 180, 210))]
            )

            triggers_seen: list[str] = []
            # Ping-pong between Room A and Room B every 1.0s with unchanging HUD bands
            title = make_synthetic_jpeg(640, 480, bg=(10, 10, 120))
            for i in range(14):
                img = title if i < 3 else (room_a if (i % 2 == 0) else room_b)
                act = agent.step(
                    Observation(
                        image=img,
                        elapsed_s=float(i) * 1.0,
                        info=info,
                        last_action={"ok": True} if i > 0 else {},
                    ),
                    t_specs,
                )
                if "trigger" in act.meta:
                    triggers_seen.append(act.meta["trigger"])

            self.assertIn("MACRO_LOOP", triggers_seen, "Alternating rooms without HUD progress must fire MACRO_LOOP")
        finally:
            agent.close()

    def test_06_multi_game_reset_reload_and_hearth_serialization(self) -> None:
        cfg = AgentConfig(slow_backend="heuristic_cv")
        agent = Agent(cfg)
        try:
            for game_num, (w, h, ctrl) in enumerate(
                [
                    (1600, 1000, "Click Play to start. Use WASD to fly, move the mouse to aim, and hold the left mouse button to fire."),
                    (1600, 900, "Click PLAY. Left-click a block to dig; hover and press Q, W, E or R to build. A pointer resting at a window edge scrolls the camera."),
                    (1600, 1000, "Traverse a turn-based dungeon; use arrow keys for one grid step per press. Press R to play again."),
                ],
                start=1,
            ):
                t_specs = make_tools(w, h)
                img1 = make_synthetic_jpeg(w, h, bg=(30 * game_num, 50, 70), rects=[((w // 2 - 80, h // 2 - 30, w // 2 + 80, h // 2 + 30), (240, 200, 50))])
                img2 = make_synthetic_jpeg(w, h, bg=(20, 90, 40 * game_num), rects=[((200, 200, 500, 450), (190, 70, 90))])
                info = {"description": "Maximize score.", "controls": ctrl, "width": w, "height": h, "remaining_s": 500.0}

                for step_i, (el, im) in enumerate([(0.2, img1), (1.0, img2), (2.0, img2), (3.0, img2)]):
                    dropped = [{"tool": "click", "code": "reload", "reason": "reloaded"}] if step_i == 2 else []
                    last_act = {} if step_i == 0 else {"ok": True, **({"dropped": dropped} if dropped else {})}
                    act = agent.step(Observation(image=im, elapsed_s=el, info=info, last_action=last_act), t_specs)

                    # Validate against both gga.protocol.validate and GGA worker/Hearth JSON wire rules!
                    validate(act.tool, act.params, w, h)
                    wire = json.loads(_worker_action_reply(act))["action"]
                    self.assertEqual(wire["meta"]["game_idx"], game_num)
        finally:
            agent.close()

    def test_07_gemma4_api_backend_wire_and_thinking_filter(self) -> None:
        """Verify GemmaAPISlowBackend multimodal REST payload, header auth, and thought-part filtering."""
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        from gga_agent.guardrails import FailureEvent, TickRecord, extract_frame_features
        from gga_agent.slow_path import FailureCriticJob, GemmaAPISlowBackend, HeuristicCVSlowBackend, System2PlanJob

        captured: dict = {}

        class _MockGeminiHandler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                captured["path"] = self.path
                captured["api_key"] = self.headers.get("x-goog-api-key")
                length = int(self.headers.get("Content-Length", "0"))
                captured["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                # Simulate Gemma 4 returning a thinking part + fenced JSON output
                reply = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "Orange hazard ahead on center line; dodge right."},
                                    {
                                        "text": '```json\n{"mode": "ACTIVE_PLAY", "target_nx": 0.62, "target_ny": 0.70, '
                                                '"preferred_keys": ["ArrowRight"], "avoid_keys": ["ArrowLeft"], '
                                                '"hotkey": null, "rationale": "dodge_orange_right"}\n```'
                                    },
                                ]
                            }
                        }
                    ]
                }
                raw = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = HTTPServer(("127.0.0.1", 0), _MockGeminiHandler)
        port = server.server_address[1]
        thr = threading.Thread(target=server.serve_forever, daemon=True)
        thr.start()
        try:
            cfg = AgentConfig(
                slow_backend="gemma_api",
                gemini_api_key="test-key-123",
                gemma_api_model="gemma-4-26b-a4b-it",
                gemini_api_base=f"http://127.0.0.1:{port}/v1beta",
            )
            backend = GemmaAPISlowBackend(cfg, fallback=HeuristicCVSlowBackend(cfg))
            jpg = make_synthetic_jpeg(640, 640)
            feat = extract_frame_features(jpg, None, 640, 640, cfg)
            rec = TickRecord(1, 0.4, 2, feat.playfield_dhash, feat.full_dhash, 0.02, 0.01, "press_key", {"key": "Space"}, feat.thumb_rgb, feat.lowres_jpeg)
            prof = parse_brief("Stay on green line, avoid orange squares.", "Press Space; arrow keys steer.")
            job = System2PlanJob(1, 2, 0.4, 640, 640, False, 0, 1, [], prof, [rec], [])
            sub = backend.plan(job)

            self.assertEqual(captured["api_key"], "test-key-123")
            self.assertIn("gemma-4-26b-a4b-it:generateContent", captured["path"])
            sent_parts = captured["body"]["contents"][0]["parts"]
            self.assertEqual(sent_parts[0]["inline_data"]["mime_type"], "image/jpeg")
            self.assertEqual(sub.mode, "ACTIVE_PLAY")
            self.assertEqual(sub.target_xy, (0.62, 0.70))
            self.assertEqual(sub.preferred_keys, ("ArrowRight",))
            self.assertEqual(sub.backend_source, "gemma4_api:gemma-4-26b-a4b-it")
        finally:
            server.shutdown()
            server.server_close()

    def test_08_benchmark_5th_genre_puzzle_and_baselines(self) -> None:
        """Verify 5th synthetic Puzzle genre parses zero-shot and all benchmark baselines produce valid actions."""
        from benchmarks.baselines import build_agent
        from benchmarks.local_readers import FIVE_GENRE_BENCHMARK, normalize_score
        from benchmarks.runner import _grid_2048_spec

        spec = _grid_2048_spec()
        prof = parse_brief(spec.description, spec.controls)
        self.assertEqual(prof.archetype, "TURN_BASED_GRID")
        self.assertTrue(prof.is_turn_based)
        self.assertEqual(prof.restart_triggers[0], "r")

        self.assertEqual(len(FIVE_GENRE_BENCHMARK), 5)
        self.assertAlmostEqual(normalize_score(781.0, FIVE_GENRE_BENCHMARK["off_line"]), 1.0)
        self.assertAlmostEqual(normalize_score(1.0, FIVE_GENRE_BENCHMARK["blarglike"]), 0.0)

        t_specs = make_tools(640, 640)
        jpg = make_synthetic_jpeg(640, 640)
        obs = Observation(
            image=jpg,
            elapsed_s=0.2,
            info={"description": spec.description, "controls": spec.controls, "width": 640, "height": 640},
        )
        for name in ("idle", "random", "kaggle_starter", "gga_cpu"):
            ag = build_agent(name)
            try:
                act = ag.step(obs, t_specs)
                validate(act.tool, act.params, 640, 640)
            finally:
                if hasattr(ag, "close"):
                    ag.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
