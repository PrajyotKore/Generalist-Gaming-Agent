"""Fast Path — System 1: Fast Reactive Executor (<50 ms CPU, Single Key-Owner).

Implements Section 4.2, ADR-04, ADR-05, FMEA-1, FMEA-3, FMEA-5:
- Strictly owns all keyboard/mouse action dispatch (System 2 only posts EpochStampedSubgoals)
- Drops stale System 2 subgoals when subgoal.epoch_id != current_epoch_id
- Zero-shot menu/start/restart resolver using parsed brief triggers + visual UI button boxes
- Four generalist visuomotor micro-policies (REFLEX_STEER, TWIN_STICK_SHOOTER,
  TURN_BASED_GRID, POINTER_STRATEGY) + HYBRID_EXPLORER fallback
- Interruptible short sequence macros (2-8 steps) with ROI hazard preemption & skip continuation
- Validates every output via gga.protocol.validate() and strips non-JSON numpy scalars
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from gga.protocol import Action, Observation, ToolSpec, valid_key, validate

from .brief_parser import ControlProfile
from .config import AgentConfig
from .guardrails import FrameFeatures, GuardrailReport, hamming64
from .scratchpad import BoundedFailureScratchpad


@dataclass(slots=True)
class EpochStampedSubgoal:
    """Asynchronous high-level directive produced by System 2 and consumed by System 1."""

    epoch_id: int
    mode: str = "ACTIVE_PLAY"               # "OPEN_OR_RESTART" | "ACTIVE_PLAY" | "ESCAPE_LOOP" | "CLICK_UI"
    archetype_override: str | None = None
    target_xy: tuple[float, float] | None = None
    preferred_keys: tuple[str, ...] = ()
    avoid_keys: tuple[str, ...] = ()
    hotkey_to_press: str | None = None
    rationale: str = ""
    backend_source: str = "init"


def sanitize_json_value(val: Any) -> Any:
    """Recursively convert NumPy scalars/tuples into plain JSON-serializable Python types."""
    if val is None or type(val) in (str, int, bool):
        return val
    if type(val) is float:
        return val if math.isfinite(val) else 0.0
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        f = float(val)
        return f if math.isfinite(f) else 0.0
    if isinstance(val, dict):
        return {str(k): sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_json_value(item) for item in val]
    return str(val)


def compute_color_mask(rgb: np.ndarray, color_name: str) -> np.ndarray:
    """Fast vectorized RGB color mask on (H, W, 3) uint8 thumbnail."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    if color_name == "green":
        return (g > 110) & (g - r > 28) & (g - b > 28)
    if color_name == "orange":
        return (r > 180) & (g > 75) & (g < 195) & (b < 90) & (r - g > 25)
    if color_name == "red":
        return (r > 155) & (r - g > 55) & (r - b > 55)
    if color_name == "blue":
        return (b > 140) & (b - r > 45) & (b >= g - 15)
    if color_name == "cyan":
        return (g > 140) & (b > 140) & (g - r > 45) & (b - r > 45)
    if color_name in ("yellow", "gold"):
        return (r > 175) & (g > 155) & (b < 100)
    if color_name == "purple":
        return (r > 110) & (b > 120) & (r - g > 35) & (b - g > 35)
    if color_name == "pink":
        return (r > 185) & (b > 130) & (r - g > 45)
    if color_name == "white":
        return (r > 215) & (g > 215) & (b > 215)
    return np.zeros(r.shape, dtype=bool)


def mask_blobs(
    mask: np.ndarray,
    roi_bounds: tuple[int, int, int, int] | None = None,
) -> list[tuple[float, float, int]]:
    """Coarse 16x10 grid clustering of boolean mask pixels -> [(norm_x, norm_y, pixel_count)]."""
    h, w = mask.shape
    work = mask
    if roi_bounds is not None:
        x0, y0, x1, y1 = roi_bounds
        clipped = np.zeros_like(mask)
        clipped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        work = clipped

    total = int(np.count_nonzero(work))
    if total == 0:
        return []

    # Partition into 10x16 cells for sub-millisecond multi-object localization
    gh, gw = 10, 16
    ch, cw = max(1, h // gh), max(1, w // gw)
    blobs: list[tuple[float, float, int]] = []
    ys_idx, xs_idx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    for gy in range(gh):
        sy0, sy1 = gy * ch, h if gy == gh - 1 else (gy + 1) * ch
        for gx in range(gw):
            sx0, sx1 = gx * cw, w if gx == gw - 1 else (gx + 1) * cw
            cell = work[sy0:sy1, sx0:sx1]
            cnt = int(np.count_nonzero(cell))
            if cnt >= 2:
                mx = float(xs_idx[sy0:sy1, sx0:sx1][cell].mean()) / w
                my = float(ys_idx[sy0:sy1, sx0:sx1][cell].mean()) / h
                blobs.append((mx, my, cnt))

    blobs.sort(key=lambda b: b[2], reverse=True)
    return blobs


class System1Executor:
    """Fast Reactive Executor owning the 200 ms action loop (<50 ms CPU)."""

    def __init__(self, config: AgentConfig, scratchpad: BoundedFailureScratchpad) -> None:
        self.config = config
        self.scratchpad = scratchpad

        # Per-episode fast-path state
        self._menu_attempt: int = 0
        self._explore_step: int = 0
        self._hotkey_idx: int = 0
        self._est_player_xy: tuple[float, float] = (0.5, 0.72)

        # Turn-based directional wall-bump cache: bucket_dhash -> set of zero-delta keys
        self._wall_bumps: dict[int, set[str]] = {}
        self._prev_grid_move: tuple[int, str] | None = None

        # Telemetry counters
        self.dropped_stale_plans: int = 0
        self.preemptions: int = 0

    def reset_for_new_game(self) -> None:
        self._menu_attempt = 0
        self._explore_step = 0
        self._hotkey_idx = 0
        self._est_player_xy = (0.5, 0.72)
        self._wall_bumps.clear()
        self._prev_grid_move = None

    def _clamp_xy(self, nx: float, ny: float, width: int, height: int, margin_frac: float = 0.04) -> tuple[int, int]:
        nx_c = min(1.0 - margin_frac, max(margin_frac, float(nx)))
        ny_c = min(1.0 - margin_frac, max(margin_frac, float(ny)))
        x = min(width - 1, max(0, int(round(nx_c * (width - 1)))))
        y = min(height - 1, max(0, int(round(ny_c * (height - 1)))))
        return x, y

    def _validated_action(
        self,
        tool: str,
        params: dict[str, Any],
        width: int,
        height: int,
        meta: dict[str, Any] | None = None,
    ) -> Action:
        """Guarantee schema compliance via gga.protocol.validate(); fall back cleanly if invalid."""
        clean_params = sanitize_json_value(params)
        clean_meta = sanitize_json_value(meta or {})
        try:
            checked = validate(tool, clean_params, width, height)
            return Action(str(tool), sanitize_json_value(checked), clean_meta)
        except Exception as exc:
            clean_meta["validation_fallback"] = str(exc)[:120]
            return Action("skip", {}, clean_meta)

    def _playfield_roi(self, features: FrameFeatures, profile: ControlProfile) -> tuple[int, int, int, int]:
        th, tw = features.thumb_gray.shape
        if profile.centered_square_playfield and features.width > 0 and features.height > 0:
            # Central square canvas (e.g. 512x512 inside 640x640 -> ~10% margin)
            x0, x1 = int(tw * 0.10), int(tw * 0.90)
            y0, y1 = int(th * 0.10), int(th * 0.90)
            return x0, y0, x1, y1
        margin_x = 0.10 if profile.avoid_window_edges else 0.04
        margin_y = 0.10 if profile.avoid_window_edges else 0.06
        return int(tw * margin_x), int(th * margin_y), int(tw * (1.0 - margin_x)), int(th * (1.0 - margin_y))

    def _detect_immediate_hazard(
        self,
        features: FrameFeatures,
        profile: ControlProfile,
    ) -> tuple[bool, float, float]:
        """Check ROI around estimated player position for imminent hazard blobs (<1.5 ms)."""
        px, py = self._est_player_xy
        rad = self.config.hazard_preempt_radius_frac
        roi = self._playfield_roi(features, profile)

        for cname in profile.avoid_colors:
            mask = compute_color_mask(features.thumb_rgb, cname)
            for bx, by, _ in mask_blobs(mask, roi):
                # Focus on hazards approaching or overlapping player radius
                if abs(bx - px) <= rad and (py - rad * 1.6) <= by <= (py + rad * 0.9):
                    return True, bx, by

        # Generic motion-based proximity check for reflex/shooter games without named avoid_colors
        if not profile.avoid_colors and features.intra_motion is not None:
            th, tw = features.intra_motion.shape
            x0 = max(0, int((px - rad) * tw))
            x1 = min(tw, int((px + rad) * tw))
            y0 = max(0, int((py - rad) * th))
            y1 = min(th, int((py + rad) * th))
            patch = features.intra_motion[y0:y1, x0:x1]
            if patch.size > 0 and float(np.mean(patch > 0.14)) > 0.22:
                # High unexpected motion spike inside player bounding box
                cy = (y0 + y1) / (2.0 * th)
                cx = (x0 + x1) / (2.0 * tw)
                return True, cx, cy

        return False, 0.0, 0.0

    def _resolve_menu_or_restart(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        is_restart: bool,
    ) -> Action:
        """Execute start or restart triggers (keys or detected UI buttons)."""
        w, h = features.width, features.height
        triggers = list(profile.restart_triggers if is_restart else profile.start_triggers)
        if not triggers:
            triggers = ["click_button", "Space", "Enter"]

        idx = self._menu_attempt % (len(triggers) + max(1, len(features.ui_buttons)))
        self._menu_attempt += 1
        margin = 0.10 if profile.avoid_window_edges else 0.05

        if idx < len(triggers):
            trig = triggers[idx]
        else:
            trig = "click_button"

        if trig == "click_button":
            if features.ui_buttons:
                btn_idx = (self._menu_attempt - 1) % len(features.ui_buttons)
                nx, ny, _ = features.ui_buttons[btn_idx]
                if not self.scratchpad.is_point_blocked(nx, ny, features.playfield_dhash, obs.elapsed_s):
                    x, y = self._clamp_xy(nx, ny, w, h, margin_frac=margin)
                    return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "menu_ui_btn"})
            # Fallback to central-lower play button coordinates
            ny_fallback = 0.56 if (self._menu_attempt % 2 == 1) else 0.50
            x, y = self._clamp_xy(0.50, ny_fallback, w, h, margin_frac=margin)
            return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "menu_center_click"})

        if trig == "click_center":
            x, y = self._clamp_xy(0.50, 0.50, w, h, margin_frac=margin)
            return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "menu_center"})

        key = trig if valid_key(trig) else "Space"
        return self._validated_action("press_key", {"key": key, "hold_ms": 110}, w, h, {"s1": f"menu_key:{key}"})

    def _select_allowed_keys(
        self,
        candidates: tuple[str, ...],
        dhash: int,
        elapsed_s: float,
        subgoal: EpochStampedSubgoal | None,
    ) -> list[tuple[str, float]]:
        """Rank movement/action keys after applying Scratchpad guardrails and System 2 preferences."""
        avoid_s2 = set(subgoal.avoid_keys) if subgoal else set()
        prefer_s2 = set(subgoal.preferred_keys) if subgoal else set()
        scored: list[tuple[str, float]] = []
        for k in candidates:
            if not valid_key(k):
                continue
            hard_blocked, penalty = self.scratchpad.key_penalty(k, dhash, elapsed_s)
            if hard_blocked:
                continue
            score = 1.0 - penalty
            if k in avoid_s2:
                score -= 0.30
            if k in prefer_s2:
                score += 0.35
            scored.append((k, score))
        if not scored:
            # Never leave System 1 completely keyless if every key expired/collided
            scored = [(k, 0.1) for k in candidates if valid_key(k)]
        return scored

    def _act_reflex_steer(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Visuomotor policy for real-time steering, line-following, racing, and dodging."""
        w, h = features.width, features.height
        roi = self._playfield_roi(features, profile)
        up_k, down_k, left_k, right_k = (
            profile.movement_keys
            if len(profile.movement_keys) >= 4
            else ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        )

        # Estimate player position: check blue/self blobs or intra_motion in lower-mid playfield
        px, py = self._est_player_xy
        if features.intra_motion is not None:
            th, tw = features.intra_motion.shape
            mot = features.intra_motion.copy()
            # Mask out falling obstacles at very top when localizing player
            mot[: int(th * 0.25), :] *= 0.3
            if float(mot.max()) > 0.08:
                yx = np.argwhere(mot > float(mot.max()) * 0.65)
                if len(yx) > 0:
                    py = 0.65 * py + 0.35 * float(yx[:, 0].mean() / th)
                    px = 0.55 * px + 0.45 * float(yx[:, 1].mean() / tw)
                    self._est_player_xy = (px, py)

        # Compute zero-shot color steering forces if brief mentions stay/avoid/collect colors
        has_color_rules = bool(profile.stay_colors or profile.avoid_colors or profile.collect_colors)
        vx, vy = 0.0, 0.0

        if has_color_rules:
            # 1. Anchor pull toward stay_colors (e.g., green line)
            anchor_x = 0.50
            for cname in profile.stay_colors:
                blobs = mask_blobs(compute_color_mask(features.thumb_rgb, cname), roi)
                if blobs:
                    total_w = sum(b[2] for b in blobs[:4])
                    anchor_x = sum(b[0] * b[2] for b in blobs[:4]) / max(1, total_w)
                    break
            vx += (anchor_x - px) * 1.65
            # Keep comfortable vertical buffer (~68% down screen) for reaction time
            vy += (0.68 - py) * 0.85

            # 2. Strong hazard repulsion from approaching avoid_colors (e.g., orange squares)
            imminent_hazard = False
            for cname in profile.avoid_colors:
                for bx, by, cnt in mask_blobs(compute_color_mask(features.thumb_rgb, cname), roi):
                    # Hazards above or level with player
                    dy = py - by
                    dx = px - bx
                    if -0.10 <= dy <= 0.38 and abs(dx) <= 0.20:
                        imminent_hazard = True
                        # Dodge laterally away from hazard (break symmetry away from wall)
                        escape_dir = 1.0 if (dx > 0.01 or (abs(dx) <= 0.01 and px < 0.52)) else -1.0
                        urgency = (0.40 - max(-0.05, dy)) * 3.8
                        vx += escape_dir * urgency
                        if dy < 0.14:
                            vy += 0.35  # back up slightly if hazard is directly ahead

            # 3. Opportunistic pull toward nearby collect_colors (e.g., blue healing squares) when safe
            if not imminent_hazard:
                for cname in profile.collect_colors:
                    for bx, by, _ in mask_blobs(compute_color_mask(features.thumb_rgb, cname), roi)[:3]:
                        if abs(bx - anchor_x) <= 0.24 and -0.05 <= (py - by) <= 0.32:
                            vx += (bx - px) * 1.25
                            vy += (by - py) * 0.45
                            break

            # Micro-pulse sequence with explicit duration 0 release so player doesn't overshoot line
            chosen_keys: list[str] = []
            if abs(vx) > 0.035:
                chosen_keys.append(right_k if vx > 0 else left_k)
            if abs(vy) > 0.08:
                chosen_keys.append(down_k if vy > 0 else up_k)

            # Update dead-reckoned player estimate
            if right_k in chosen_keys:
                self._est_player_xy = (min(0.85, px + 0.045), py)
            elif left_k in chosen_keys:
                self._est_player_xy = (max(0.15, px - 0.045), py)

            if not chosen_keys:
                # Already aligned on safe track with no imminent hazard -> release held keys cleanly
                if obs.held.get("keys"):
                    return self._validated_action(
                        "sequence",
                        {"steps": [{"keys": [], "duration_ms": 0}]},
                        w,
                        h,
                        {"s1": "reflex_hold_track"},
                    )
                return self._validated_action("wait", {"duration_ms": 80}, w, h, {"s1": "reflex_on_track"})

            pulse_ms = 110 if abs(vx) > 0.18 else 65
            steps = [
                {"keys": chosen_keys[:2], "duration_ms": pulse_ms},
                {"keys": [], "duration_ms": 0},
            ]
            return self._validated_action("sequence", {"steps": steps}, w, h, {"s1": "reflex_color_steer"})

        # Generic continuous reflex policy (platformer / racer without color brief)
        allowed = dict(
            self._select_allowed_keys(profile.movement_keys, features.playfield_dhash, obs.elapsed_s, subgoal)
        )
        self._explore_step += 1
        if subgoal and subgoal.mode == "ESCAPE_LOOP":
            primary = left_k if (self._explore_step % 2 == 0) else up_k
        elif subgoal and subgoal.preferred_keys:
            primary = next((k for k in subgoal.preferred_keys if k in allowed), right_k)
        else:
            # Cycle forward + periodic jump/up pulse
            primary = right_k if right_k in allowed else next(iter(allowed), "ArrowRight")

        steps = [{"keys": [primary], "duration_ms": 150}]
        if (self._explore_step % 4 == 0) and up_k in allowed and up_k != primary:
            steps.append({"keys": [primary, up_k], "duration_ms": 100})
        return self._validated_action("sequence", {"steps": steps}, w, h, {"s1": "reflex_generic"})

    def _act_twin_stick_shooter(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Visuomotor policy for 2D shooters requiring WASD/Arrows flight + mouse aim + hold fire."""
        w, h = features.width, features.height
        up_k, down_k, left_k, right_k = (
            profile.movement_keys
            if len(profile.movement_keys) >= 4
            else ("w", "s", "a", "d")
        )
        self._explore_step += 1

        # Locate salient moving or bright non-center target blobs to aim at
        aim_nx, aim_ny = 0.55, 0.38
        if subgoal and subgoal.target_xy is not None:
            aim_nx, aim_ny = subgoal.target_xy

        th, tw = features.thumb_gray.shape
        score_map = features.thumb_gray.copy()
        if features.intra_motion is not None:
            score_map = score_map * 0.4 + features.intra_motion * 1.8
        # Suppress top HUD bar and exact player center (0.45..0.55, 0.45..0.55)
        score_map[: int(th * 0.11), :] = 0.0
        score_map[int(th * 0.44) : int(th * 0.56), int(tw * 0.44) : int(tw * 0.56)] *= 0.2

        flat_idx = int(np.argmax(score_map))
        ty, tx = divmod(flat_idx, tw)
        if float(score_map[ty, tx]) > 0.12:
            aim_nx = float(tx) / tw
            aim_ny = float(ty) / th

        ax, ay = self._clamp_xy(aim_nx, aim_ny, w, h, margin_frac=0.07)
        # Second sweep point slightly leading the target for continuous laser spread
        lead_angle = (self._explore_step * 0.65) % (2.0 * math.pi)
        ax2, ay2 = self._clamp_xy(
            aim_nx + 0.06 * math.cos(lead_angle),
            aim_ny + 0.06 * math.sin(lead_angle),
            w,
            h,
            margin_frac=0.07,
        )

        # Strafe orbit perpendicular to aim vector while avoiding stuck edges
        dx, dy = aim_nx - 0.5, aim_ny - 0.5
        move_keys: list[str] = []
        if math.hypot(dx, dy) < 0.22:
            # Too close -> evade opposite direction
            move_keys.append(left_k if dx > 0 else right_k)
            move_keys.append(up_k if dy > 0 else down_k)
        else:
            # Orbit/advance smoothly
            orbit_phase = self._explore_step % 8
            if orbit_phase in (0, 1, 2):
                move_keys = [up_k, right_k]
            elif orbit_phase in (3, 4):
                move_keys = [right_k, down_k]
            elif orbit_phase in (5, 6):
                move_keys = [down_k, left_k]
            else:
                move_keys = [left_k, up_k]

        allowed = {
            k
            for k, _ in self._select_allowed_keys(
                tuple(move_keys), features.playfield_dhash, obs.elapsed_s, subgoal
            )
        }
        active_keys = [k for k in move_keys if k in allowed] or [up_k]
        btns = ["left"] if profile.hold_left_fire else []

        # Short 3-step sequence (~240 ms) keeps left-mouse firing & ship thrusters active while thinking
        steps: list[dict[str, Any]] = [
            {"keys": active_keys[:2], "buttons": btns, "x": ax, "y": ay, "duration_ms": 90},
            {"keys": active_keys[:1], "buttons": btns, "x": ax2, "y": ay2, "duration_ms": 90},
            {"keys": [], "buttons": btns, "x": ax2, "y": ay2, "duration_ms": 60},
        ]
        return self._validated_action("sequence", {"steps": steps}, w, h, {"s1": "twin_stick_combat"})

    def _act_turn_based_grid(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Discrete turn-based grid policy with animation-settle wait and wall-bump pruning."""
        w, h = features.width, features.height
        dhash = features.playfield_dhash

        # Wait for step animation to finish if brief warned presses during animation are ignored
        if (
            profile.wait_for_animation
            and features.intra_motion is not None
            and float(features.intra_motion.mean()) > 0.022
        ):
            return self._validated_action("wait", {"duration_ms": 90}, w, h, {"s1": "grid_wait_anim"})

        # Record wall bump if previous grid press produced near-zero playfield delta
        if self._prev_grid_move is not None:
            prev_hash, prev_key = self._prev_grid_move
            if report.turn > 2 and report.pixel_delta < 0.0035 and hamming64(prev_hash, dhash) <= 2:
                bucket = self._find_wall_bucket(prev_hash)
                self._wall_bumps.setdefault(bucket, set()).add(prev_key)

        bucket = self._find_wall_bucket(dhash)
        bumped = self._wall_bumps.get(bucket, set())

        # If all 4 directions bumped (e.g. battery hit 0 / run ended text on screen), trigger restart key!
        dirs = (
            profile.movement_keys
            if len(profile.movement_keys) >= 4
            else ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        )
        if len(bumped) >= len(dirs):
            self._wall_bumps.pop(bucket, None)
            self._prev_grid_move = None
            return self._resolve_menu_or_restart(obs, features, profile, report, is_restart=True)

        # Score each cardinal direction by high-saturation item/stairs saliency + novelty
        rgb = features.thumb_rgb.astype(np.float32)
        sat = (rgb.max(axis=2) - rgb.min(axis=2)) / 255.0
        th, tw = sat.shape
        cy, cx = th // 2, tw // 2

        up_k, down_k, left_k, right_k = dirs[:4]
        quad_scores = {
            up_k: float(sat[int(th * 0.12) : cy, int(tw * 0.20) : int(tw * 0.80)].mean()),
            down_k: float(sat[cy : int(th * 0.88), int(tw * 0.20) : int(tw * 0.80)].mean()),
            left_k: float(sat[int(th * 0.15) : int(th * 0.85), int(tw * 0.12) : cx].mean()),
            right_k: float(sat[int(th * 0.15) : int(th * 0.85), cx : int(tw * 0.88)].mean()),
        }

        ranked = self._select_allowed_keys(dirs[:4], dhash, obs.elapsed_s, subgoal)
        self._explore_step += 1
        opposite = {up_k: down_k, down_k: up_k, left_k: right_k, right_k: left_k}
        last_key = self._prev_grid_move[1] if self._prev_grid_move else None

        best_key = dirs[self._explore_step % len(dirs)]
        best_val = -1e9
        for idx, (k, base_sc) in enumerate(ranked):
            if k in bumped:
                continue
            val = base_sc + quad_scores.get(k, 0.0) * 1.4
            # Avoid immediate 180-degree backtracking unless forced
            if last_key and opposite.get(last_key) == k and report.macro_loop_count < 2:
                val -= 0.28
            # Deterministic exploration tie-breaker
            val += 0.06 * math.sin(self._explore_step * 1.3 + idx * 1.7)
            if val > best_val:
                best_val = val
                best_key = k

        self._prev_grid_move = (dhash, best_key)
        return self._validated_action("press_key", {"key": best_key, "hold_ms": 80}, w, h, {"s1": f"grid:{best_key}"})

    def _find_wall_bucket(self, dhash: int) -> int:
        for existing in self._wall_bumps:
            if hamming64(existing, dhash) <= 2:
                return existing
        return dhash

    def _act_pointer_strategy(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Pointer + hotkey policy for RTS, base-defense, digging, and management games."""
        w, h = features.width, features.height
        margin = 0.11 if profile.avoid_window_edges else 0.06
        self._explore_step += 1

        # Locate high-gradient frontier tiles (boundary between open cavern & diggable blocks / build spots)
        gray = features.thumb_gray
        th, tw = gray.shape
        x0, y0, x1, y1 = self._playfield_roi(features, profile)
        gx = np.abs(gray[:, 1:] - gray[:, :-1])
        gy = np.abs(gray[1:, :] - gray[:-1, :])
        frontier = gx[:-1, :] + gy[:, :-1]

        mask = np.zeros_like(frontier)
        mask[y0 : min(y1, mask.shape[0]), x0 : min(x1, mask.shape[1])] = frontier[
            y0 : min(y1, mask.shape[0]), x0 : min(x1, mask.shape[1])
        ]

        # Cycle across top frontier sectors so we dig, expand, and build around the base
        phase = self._explore_step % 5
        if subgoal and subgoal.target_xy is not None and phase == 0:
            nx, ny = subgoal.target_xy
        else:
            # Sample deterministic spiral/grid offsets around center-west/east frontier
            angle = self._explore_step * 0.85
            radius = 0.10 + 0.18 * ((self._explore_step % 7) / 6.0)
            nx = 0.48 + radius * math.cos(angle)
            ny = 0.50 + radius * 0.75 * math.sin(angle)

            # Snap toward local frontier peak inside a search window
            wx0 = max(x0, int((nx - 0.10) * tw))
            wx1 = min(min(x1, mask.shape[1]), int((nx + 0.10) * tw))
            wy0 = max(y0, int((ny - 0.10) * th))
            wy1 = min(min(y1, mask.shape[0]), int((ny + 0.10) * th))
            win = mask[wy0:wy1, wx0:wx1]
            if win.size > 0 and float(win.max()) > 0.08:
                py_rel, px_rel = divmod(int(np.argmax(win)), win.shape[1])
                nx = (wx0 + px_rel) / tw
                ny = (wy0 + py_rel) / th

        px, py = self._clamp_xy(nx, ny, w, h, margin_frac=margin)

        # Every 3rd step, hover a build spot and trigger one of the parsed build hotkeys (e.g. Q, W, E, R)
        if profile.action_hotkeys and phase in (2, 4):
            hk = (
                subgoal.hotkey_to_press
                if (subgoal and subgoal.hotkey_to_press in profile.action_hotkeys)
                else profile.action_hotkeys[self._hotkey_idx % len(profile.action_hotkeys)]
            )
            self._hotkey_idx += 1
            if valid_key(hk):
                steps = [
                    {"keys": [], "x": px, "y": py, "duration_ms": 60},
                    {"keys": [hk], "x": px, "y": py, "duration_ms": 80},
                    {"keys": [], "x": px, "y": py, "duration_ms": 0},
                ]
                return self._validated_action(
                    "sequence", {"steps": steps}, w, h, {"s1": f"strategy_build:{hk}"}
                )

        # Otherwise left-click to dig / select / interact
        return self._validated_action("click", {"x": px, "y": py, "button": "left"}, w, h, {"s1": "strategy_dig_click"})

    def _act_hybrid_explorer(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Universal fallback combining keyboard probes and salient UI clicks for unknown mechanics."""
        w, h = features.width, features.height
        self._explore_step += 1

        if subgoal and subgoal.mode == "CLICK_UI" and subgoal.target_xy is not None:
            x, y = self._clamp_xy(subgoal.target_xy[0], subgoal.target_xy[1], w, h, margin_frac=0.06)
            return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "hybrid_s2_click"})

        if self._explore_step % 5 == 0 and features.ui_buttons:
            bx, by, _ = features.ui_buttons[(self._explore_step // 5) % len(features.ui_buttons)]
            if not self.scratchpad.is_point_blocked(bx, by, features.playfield_dhash, obs.elapsed_s):
                x, y = self._clamp_xy(bx, by, w, h, margin_frac=0.06)
                return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "hybrid_ui_probe"})

        ranked = self._select_allowed_keys(
            profile.movement_keys + ("Space",), features.playfield_dhash, obs.elapsed_s, subgoal
        )
        chosen = ranked[self._explore_step % len(ranked)][0]
        return self._validated_action(
            "press_key", {"key": chosen, "hold_ms": 140}, w, h, {"s1": f"hybrid_key:{chosen}"}
        )

    def act(
        self,
        obs: Observation,
        tools: list[ToolSpec],
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        latest_subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Main <50 ms System 1 entry point enforcing Single Key-Owner & Epoch Guardrails."""
        if report.is_new_game:
            self.reset_for_new_game()

        w, h = features.width, features.height

        # FMEA-1: Epoch-guarded validation of System 2 plans (drop stale Ghost Commands)
        valid_subgoal: EpochStampedSubgoal | None = None
        if latest_subgoal is not None:
            if latest_subgoal.epoch_id == report.epoch_id:
                valid_subgoal = latest_subgoal
            else:
                self.dropped_stale_plans += 1

        # 1. Check if Async Failure Critic posted a high-priority one-shot recovery fix
        pending_fix = self.scratchpad.pop_pending_fix(features.playfield_dhash, obs.elapsed_s)
        if pending_fix is not None and "tool" in pending_fix:
            return self._validated_action(
                str(pending_fix["tool"]),
                dict(pending_fix.get("params") or {}),
                w,
                h,
                {"s1": "critic_fix"},
            )

        # 2. ADR-04 / FMEA-3: Preemption check if a short sequence is currently running
        hazard_near, _, _ = self._detect_immediate_hazard(features, profile)
        if obs.program_left_s > 0.05:
            must_preempt = (
                report.epoch_changed
                or report.failure_event is not None
                or hazard_near
                or report.in_start_or_menu
            )
            if must_preempt:
                self.preemptions += 1
            else:
                return Action("skip", {}, {"s1": "continue_seq"})

        # 3. Start / Restart / Menu resolution
        if (
            report.in_start_or_menu
            or (report.is_reload and report.restarts <= self.config.max_restarts_per_episode)
            or (report.failure_event is not None and report.failure_event.kind in ("MENU_RETURN", "MICRO_STUCK"))
            or (valid_subgoal is not None and valid_subgoal.mode == "OPEN_OR_RESTART")
        ):
            is_restart = report.turn > 3 or report.is_reload or (
                report.failure_event is not None and report.failure_event.kind == "MENU_RETURN"
            )
            return self._resolve_menu_or_restart(obs, features, profile, report, is_restart=is_restart)

        # 4. Route to generalist visuomotor micro-policy
        archetype = (
            valid_subgoal.archetype_override
            if (valid_subgoal and valid_subgoal.archetype_override)
            else profile.archetype
        )
        if archetype == "TURN_BASED_GRID":
            return self._act_turn_based_grid(obs, features, profile, report, valid_subgoal)
        if archetype == "TWIN_STICK_SHOOTER":
            return self._act_twin_stick_shooter(obs, features, profile, report, valid_subgoal)
        if archetype == "POINTER_STRATEGY":
            return self._act_pointer_strategy(obs, features, profile, report, valid_subgoal)
        if archetype == "REFLEX_STEER":
            return self._act_reflex_steer(obs, features, profile, report, valid_subgoal)
        return self._act_hybrid_explorer(obs, features, profile, report, valid_subgoal)
