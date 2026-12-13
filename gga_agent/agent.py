"""Main Competition Agent implementing gga.protocol.Agent (API v1.3).

Plays all 32 evaluation games sequentially with one persistent Agent instance:
- Automatic per-game state reset on obs.elapsed_s reset (and mid-game reload handling)
- Sub-5 ms Deterministic CPU Guardrail Layer (RingBuffer, EpochID, pHash Loop Map, HUD Delta)
- Fast Reactive System 1 (<50 ms CPU, Single Key-Owner, Short Preemptible Sequences)
- Non-blocking Serialized Slow-Path Worker (System 2 Planner + Async Failure Critic + Scratchpad)
- Strict JSON-safe Action.params & Action.meta sanitization + schema validation
"""
from __future__ import annotations

import time
from typing import Any

from gga.protocol import Action, Observation, ToolSpec, fallback_action

from .brief_parser import ControlProfile, parse_brief
from .config import AgentConfig
from .guardrails import GuardrailLayer, extract_frame_features
from .scratchpad import BoundedFailureScratchpad
from .slow_path import FailureCriticJob, SlowPathCoordinator, System2PlanJob
from .system1 import System1Executor, sanitize_json_value


class Agent:
    """Generalist Gaming Agent v1.0 — Asynchronous Dual-System Real-Time Controller."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self.scratchpad = BoundedFailureScratchpad(self.config)
        self.guardrails = GuardrailLayer(self.config)
        self.system1 = System1Executor(self.config, self.scratchpad)
        self.slow_path = SlowPathCoordinator(self.config, self.scratchpad)

        self._profile: ControlProfile = ControlProfile()
        self._last_dispatched_tool: str = "none"
        self._last_dispatched_params: dict[str, Any] = {}
        self._last_plan_submit_s: float = -999.0

    def _extract_viewport(self, obs: Observation, tools: list[ToolSpec]) -> tuple[int, int]:
        info = obs.info or {}
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if w > 0 and h > 0:
            return w, h
        for t in tools:
            if t.name == "click":
                props = (t.parameters or {}).get("properties") or {}
                if "x" in props and "y" in props:
                    w = int(props["x"].get("maximum", 639)) + 1
                    h = int(props["y"].get("maximum", 479)) + 1
                    return w, h
        return 1600, 1000

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Non-blocking real-time decision step (target <50 ms CPU, strict <130 ms grid cutoff)."""
        t0 = time.perf_counter()
        try:
            w, h = self._extract_viewport(obs, tools)
            features = extract_frame_features(
                obs.image,
                obs.frames,
                viewport_w=w,
                viewport_h=h,
                config=self.config,
            )

            report = self.guardrails.update(
                elapsed_s=float(obs.elapsed_s),
                last_action=obs.last_action,
                features=features,
                prev_dispatched_tool=self._last_dispatched_tool,
                prev_dispatched_params=self._last_dispatched_params,
            )

            # Reset per-game brief profile, scratchpad, and async queues on game boundary
            if report.is_new_game:
                info = obs.info or {}
                self._profile = parse_brief(
                    str(info.get("description") or ""),
                    str(info.get("controls") or ""),
                )
                self.scratchpad.reset()
                self._last_plan_submit_s = -999.0
                self._last_dispatched_tool = "none"
                self._last_dispatched_params = {}

            self.slow_path.sync_epoch(
                game_index=self.guardrails.game_index,
                epoch_id=report.epoch_id,
                is_new_game=report.is_new_game,
            )

            # Dispatch Failure Critic asynchronously whenever a deterministic trigger fires
            if report.failure_event is not None:
                self.slow_path.submit_critic(
                    FailureCriticJob(
                        game_index=self.guardrails.game_index,
                        epoch_id=report.epoch_id,
                        viewport_w=w,
                        viewport_h=h,
                        profile=self._profile,
                        event=report.failure_event,
                    )
                )

            # Dispatch System 2 Planner asynchronously on epoch changes, loops, or routine cadence
            need_plan = (
                report.epoch_changed
                or report.macro_loop_count >= 2
                or (float(obs.elapsed_s) - self._last_plan_submit_s) >= self.config.system2_plan_interval_s
            )
            if need_plan:
                self._last_plan_submit_s = float(obs.elapsed_s)
                self.slow_path.submit_plan(
                    System2PlanJob(
                        game_index=self.guardrails.game_index,
                        epoch_id=report.epoch_id,
                        elapsed_s=float(obs.elapsed_s),
                        viewport_w=w,
                        viewport_h=h,
                        in_start_or_menu=report.in_start_or_menu,
                        macro_loop_count=report.macro_loop_count,
                        hud_progress_total=report.hud_progress_total,
                        ui_buttons=list(features.ui_buttons),
                        profile=self._profile,
                        mini_clip=self.guardrails.ring.recent(4),
                        active_rules=self.scratchpad.snapshot_summary(float(obs.elapsed_s)),
                    )
                )

            # Fast-path System 1 reactive execution (never waits for slow_path!)
            subgoal = self.slow_path.latest_subgoal()
            action = self.system1.act(
                obs=obs,
                tools=tools,
                features=features,
                profile=self._profile,
                report=report,
                latest_subgoal=subgoal,
            )

            self._last_dispatched_tool = action.tool
            self._last_dispatched_params = dict(action.params)

            step_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if self.config.enable_verbose_meta:
                telemetry = {
                    **(action.meta or {}),
                    "game_idx": self.guardrails.game_index,
                    "turn": self.guardrails.turn,
                    "epoch": report.epoch_id,
                    "archetype": self._profile.archetype,
                    "backend": self.slow_path.backend_name,
                    "step_ms": step_ms,
                    "p_delta": round(report.pixel_delta, 4),
                    "hud_prog": report.hud_progress_total,
                    "rules": len(self.scratchpad),
                    "s2_ok": self.slow_path.plans_completed,
                    "s2_drop": self.slow_path.plans_discarded_stale + self.system1.dropped_stale_plans,
                    "preempt": self.system1.preemptions,
                }
                if report.failure_event is not None:
                    telemetry["trigger"] = report.failure_event.kind
                if subgoal is not None and subgoal.epoch_id == report.epoch_id:
                    telemetry["s2_mode"] = subgoal.mode
                action.meta = sanitize_json_value(telemetry)

            return action
        except Exception as exc:
            # Hard resilience guarantee: never crash the inference server
            return fallback_action({"agent_step_recovered": str(exc)[:160]})

    def close(self) -> None:
        self.slow_path.close()
