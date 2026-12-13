# GGA v1.0 Architecture, ADRs & FMEA Guardrails

This document describes the implemented v1.0 architecture of the **Generalist Gaming Agent (GGA)**, derived from [GGA_System_Architecture_Draft_v1.docx](./GGA_System_Architecture_Draft_v1.docx) and adapted for **dual-mode parity** between a basic Zero-LLM Windows machine and Kaggle's offline **NVIDIA RTX Pro 6000 (96 GB VRAM)** evaluation sandbox.

---

## 1. Core Architectural Thesis

> **Different decisions belong on different clocks.**

In Kaggle GGA (API `v1.3`), games run continuously at **20 FPS** with a decision grid point every **4 frames (200 ms)**. Because transport and serialization consume ~60–70 ms, `Agent.step()` must return in **< 130 ms** to take effect on the very next grid point (`lag = 1`). Multi-second Vision-Language Model (VLM) calls cannot live on the synchronous action loop.

```mermaid
flowchart LR
    Env["Browser Game Env (20 FPS / 200 ms Grid)"] -->|"Observation + Tools"| Guard["CPU Guardrail Layer (<5 ms)"]
    Guard -->|"Ring Buffer + Epoch ID + dHash + HUD Delta"| S1["System 1: Fast Reactive Executor (<50 ms CPU)"]
    S1 -->|"Validated Action / Short sequence / skip"| Env

    Guard -->|"Non-blocking Job Submit"| Queue["Serialized Async Slow Queue (Daemon Thread)"]
    Queue --> Backend{"Pluggable SlowPathBackend"}
    Backend -->|"Local CPU / Kaggle Fallback"| Heur["HeuristicCVSlowBackend (0 GB VRAM)"]
    Backend -->|"Local Testing (0 GB VRAM)"| Gemma["GemmaAPISlowBackend (gemma-4-26b-a4b-it / 31b-it)"]
    Backend -->|"Kaggle Offline RTX Pro 6000"| VLLM["VLLMSlowBackend (localhost:8000 vLLM)"]

    Heur -->|"EpochStampedSubgoal / FailureRule"| Pad["Epoch Validator + Bounded Scratchpad (Max 8 Rules, Strike Escalation, TTL)"]
    Gemma -->|"EpochStampedSubgoal / FailureRule"| Pad
    VLLM -->|"EpochStampedSubgoal / FailureRule"| Pad
    Pad -->|"Active Subgoal + Hard Guardrails"| S1
```

---

## 2. Module-by-Module Map (`gga_agent/`)

| Module | Responsibility | Target Budget |
| :--- | :--- | :--- |
| `gga_agent/config.py` | Runtime budgets, latency/TTL constants, automatic local `.env` loader (no-op on Kaggle). | 0 ms |
| `gga_agent/brief_parser.py` | Zero-shot NLP + color-semantics parser on `obs.info["description"]` & `obs.info["controls"]` (never reads `game_id`, `title`, or `genre`). | `< 1 ms` (Turn 1) |
| `gga_agent/guardrails.py` | Single-pass JPEG decode (`160×100` thumb + `512px` VLM frame), 40-tick `RollingRingBuffer`, monotonic `epoch_id`, 64-bit `dHash` loop detector, HUD band delta tracker, UI button detector, deterministic `FailureTrigger`. | `2–4 ms` / tick |
| `gga_agent/scratchpad.py` | Thread-safe `BoundedFailureScratchpad` (max 8 deduplicated rules, `strike_count` `1 = hypothesis`, `2+ = hard guardrail`, `150 s` TTL decay). | `< 0.2 ms` / tick |
| `gga_agent/system1.py` | Fast Reactive Executor & exclusive key owner: menu/restart resolver, 4 generalist visuomotor micro-policies (`REFLEX_STEER`, `TWIN_STICK_SHOOTER`, `TURN_BASED_GRID`, `POINTER_STRATEGY`, plus `HYBRID_EXPLORER`), short preemptible `sequence` dispatcher, strict `gga.protocol.validate()` + NumPy JSON sanitizer. | `15–70 ms` / tick |
| `gga_agent/slow_path.py` | Single background daemon thread serializing `FailureCriticJob` (Priority 0) and `System2PlanJob` (Priority 1) across `VLLMSlowBackend`, `GemmaAPISlowBackend`, and `HeuristicCVSlowBackend`. Includes key alias normalization (`normalize_key`) and `<think>` block stripping. | `1.0–4.5 s` async (non-blocking) |
| `gga_agent/agent.py` | Competition-compliant `Agent` class handling 32 sequential games, `obs.elapsed_s` game-boundary resets, mid-game `reload`/`relaunch` recovery, and structured JSON telemetry in `Action.meta`. | `< 85 ms` total |

---

## 3. Architectural Decision Record (ADR-01 to ADR-06)

| ADR | Decision | Implementation Anchor |
| :--- | :--- | :--- |
| **ADR-01** | Asynchronous Dual-System (`System 1` + `System 2`) over single synchronous VLM loop | `System1Executor.act()` never waits for `SlowPathCoordinator` |
| **ADR-02** | Offload root-cause failure analysis from System 1 to an Async Background Critic | `SlowPathCoordinator.submit_critic()` dispatches causal `t-3..t` mini-clips |
| **ADR-03** | Share one VLM across System 2 & Failure Critic via a serialized priority queue | Single `gga-slow-worker` thread (`FailureCriticJob` priority `0`, `System2PlanJob` priority `1`) |
| **ADR-04** | Cap reflex `sequence` macros at 4–12 steps with immediate ROI preemption | `reflex_max_seq_steps = 6`, `skip` continuation, `_detect_immediate_hazard()` preemption |
| **ADR-05** | Enforce monotonic `epoch_id` stamping & Single Key-Owner contract | `EpochStampedSubgoal` dropped if `subgoal.epoch_id != current_epoch_id` |
| **ADR-06** | Keep stuck/loop/failure detection 100% deterministic on CPU | `GuardrailLayer.update()` emits `ACTION_REFUSED`, `HARNESS_RELOAD`, `MENU_RETURN`, `MICRO_STUCK`, `MACRO_LOOP` |

---

## 4. Failure Mode & Effects Analysis (FMEA) Guardrails

All 5 failure modes from the design specification are covered by automated regression tests in `tests/test_architecture_fmea.py`:

1. **FMEA-1 — Context Staleness ("Ghost Command")**: Every `System2PlanJob` and `EpochStampedSubgoal` carries `epoch_id`, which increments on new game, gameplay start, reload/relaunch, major scene cuts (`pixel_delta >= 0.36`), or menu/death returns. Stale plans completing after an epoch shift are discarded twice (on worker completion and inside System 1).
2. **FMEA-2 — Memory Poisoning**: A single coincidental death (`strike_count = 1`) only creates a soft `hypothesis` penalty (`-0.35`), never banning a key. Only repeated failures (`strike_count >= 2`) or explicit harness refusals become `hard_guardrail` rules, and every rule expires after `150 s` TTL.
3. **FMEA-3 — Open-Loop `sequence` Blindness**: Reflex macros are tightly bounded (`65–240 ms`) with explicit `{"keys": [], "duration_ms": 0}` release steps where precision matters, and System 1 immediately preempts an active macro if a hazard enters the avatar ROI.
4. **FMEA-4 — Global Exploration Loops ("False Progress")**: A 64-bit playfield `dHash` visitation map (Hamming radius `<= 4`) tracks state revisits across `>= 3.5 s`. Alternating rooms without HUD change triggers `MACRO_LOOP` even when consecutive pixel delta is large.
5. **FMEA-5 — Control Thrashing & GPU Contention**: System 1 is the sole dispatcher of keyboard/pointer actions; System 2 and Failure Critic share one serialized queue against a single GPU server.

---

## 5. Intentional v1.0 Adaptations vs. Initial Draft

| Area | Draft v1.0 Spec | v1.0 Code Implementation | Phase 3/4 Roadmap Path |
| :--- | :--- | :--- | :--- |
| **VLM Backbone** | Offline `Qwen3-VL` / `Qwen2.5-VL` only | Pluggable **Gemma 4** (`gemma-4-26b-a4b-it` / `31b-it`) *or* **Qwen-VL** + local Gemma 4 API + CPU fallback | Benchmark `Gemma 4 26B-A4B` vs `Qwen3-VL-32B` on Kaggle Public LB |
| **System 1 Executor** | CPU CV micro-policy OR neural VLA (`NitroGen`) | Pure-CPU CV micro-policies across 4 archetypes (0 GB VRAM) | Benchmark lightweight VLA on 2nd CUDA stream in Phase 3 |
| **HUD Tracker** | ROI-change detector / fast OCR | Zero-dependency NumPy HUD band edge/block delta tracker (`<0.3 ms`) | Add lightweight numeric digit/health-bar direction parser |
| **Phase 1 Discovery** | 15–30 s blind key probing | Instant Turn-1 NLP + color-semantics brief parser + intra-frame motion | Combine brief parser with active key-effect calibration |
| **Structured JSON** | `vLLM` FSM `guided_json` | `thinkingLevel="MINIMAL"`, `<think>` stripping, backward `raw_decode` | Add optional vLLM `guided_json` schema constraint |
