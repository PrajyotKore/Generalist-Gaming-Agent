# `gga_agent/` — Core Runtime Agent Package

This package contains **only the pure runtime code** that is compiled into `/kaggle/working/agent.py` via `scripts/build_kaggle_artifacts.py`. Keeping evaluation harnesses and scripts outside `gga_agent/` ensures the Kaggle submission stays lean, self-contained, and zero-drift.

## Topological Build Order

`scripts/build_kaggle_artifacts.py` bundles these 7 modules in exact dependency order:

1. **`config.py`** — `AgentConfig` budgets, timeouts, TTL/strike thresholds, and local-only `.env` loader.
2. **`brief_parser.py`** — Zero-shot parser converting `obs.info["description"]` & `obs.info["controls"]` into `ControlProfile` (archetype, start/restart triggers, movement keys, build hotkeys, edge-scroll guards, and color semantics).
3. **`guardrails.py`** — Sub-5 ms CPU Guardrail Layer (`extract_frame_features`, `RollingRingBuffer`, `GuardrailLayer`, `EpochManager`, 64-bit `dHash` loop detector, HUD band delta tracker, UI button detector, `FailureTrigger`).
4. **`scratchpad.py`** — Thread-safe `BoundedFailureScratchpad` (max 8 rules, `1 strike = hypothesis`, `2+ strikes = hard guardrail`, `150 s` TTL decay).
5. **`system1.py`** — Fast Reactive Executor (`System1Executor`) owning all keyboard/pointer actions across 5 generalist policies (`REFLEX_STEER`, `TWIN_STICK_SHOOTER`, `TURN_BASED_GRID`, `POINTER_STRATEGY`, `HYBRID_EXPLORER`), short preemptible `sequence` macros, `gga.protocol.validate()`, and NumPy-safe JSON sanitization.
6. **`slow_path.py`** — Serialized async daemon worker (`SlowPathCoordinator`) sharing one priority queue across `FailureCriticJob` and `System2PlanJob` with 3 pluggable backends (`VLLMSlowBackend`, `GemmaAPISlowBackend`, `HeuristicCVSlowBackend`).
7. **`agent.py`** — Competition-compliant `Agent` implementing `step(obs: Observation, tools: list[ToolSpec]) -> Action` across 32 sequential games.

## Rules When Editing `gga_agent/`
* **Zero hardcoding by `game_id` / `title` / `genre`**: All 28 hidden evaluation games strip those fields from `obs.info`.
* **Only standard library + `numpy` + `Pillow` + `gga.protocol`**: Do not add heavy runtime dependencies here.
* **Always rebuild and verify after edits**:
  ```powershell
  python tests\test_architecture_fmea.py
  python scripts\build_kaggle_artifacts.py
  ```
