# Generalist Gaming Agent (GGA) v1.0

**Asynchronous Dual-System Real-Time Control with Parallel Failure-Memory & Deterministic CPU Guardrails** for the [Kaggle Generalist Gaming Agent (GGA)](https://kaggle.com/competitions/generalist-gaming-agent) competition (`API v1.3`).

Engineered for **100% parity** between a basic Zero-LLM local Windows PC (`0 GB VRAM`) and Kaggle's offline **NVIDIA RTX Pro 6000 (96 GB VRAM)** evaluation sandbox.

---

## Architecture Overview

Games stream raw viewport frames at **20 FPS** with a decision grid point every **4 frames (200 ms)** and never pause while the agent thinks. `Agent.step()` must return within **~130 ms** to land on the very next grid point (`lag = 1`).

```mermaid
flowchart LR
    Env["Browser Game Env (20 FPS / 200 ms Grid)"] -->|"Observation + Tools"| Guard["CPU Guardrail Layer (<5 ms)"]
    Guard -->|"Ring Buffer + Epoch ID + dHash + HUD Delta"| S1["System 1: Fast Reactive Executor (<50 ms CPU)"]
    S1 -->|"Validated Action / Short sequence / skip"| Env

    Guard -->|"Non-blocking Job Submit"| Queue["Serialized Async Slow Queue (Daemon Thread)"]
    Queue --> Backend{"SlowPathBackend Router"}
    Backend -->|"Local CPU / Kaggle Fallback"| Heur["HeuristicCVSlowBackend (0 GB VRAM)"]
    Backend -->|"Local VLM Testing (0 GB VRAM)"| Gemma["GemmaAPISlowBackend (gemma-4-26b-a4b-it / 31b-it)"]
    Backend -->|"Kaggle Offline RTX Pro 6000"| VLLM["VLLMSlowBackend (localhost:8000 vLLM)"]

    Heur -->|"EpochStampedSubgoal / FailureRule"| Pad["Epoch Validator + Bounded Scratchpad (Max 8 Rules, Strike Count, TTL)"]
    Gemma -->|"EpochStampedSubgoal / FailureRule"| Pad
    VLLM -->|"EpochStampedSubgoal / FailureRule"| Pad
    Pad -->|"Active Subgoal + Hard Guardrails"| S1
```

### Key Design Guarantees (ADRs 01–06 & FMEA 1–5)
* **Non-Blocking Fast Path**: `System1Executor` runs in **~21–84 ms** on CPU across `640×640` to `1600×1000` viewports even while a 31B multimodal VLM runs asynchronously in the background.
* **Ghost Command Prevention (FMEA-1)**: Monotonic `epoch_id` increments on new games, gameplay starts, reloads, scene cuts, and menu returns; stale slow-path plans are automatically dropped.
* **Memory Poisoning Guardrail (FMEA-2)**: `BoundedFailureScratchpad` caps active rules at `8`, treats strike `1` as a soft hypothesis, escalates strike `2+` to a hard guardrail, and expires rules after `150 s` TTL.
* **Open-Loop Preemption (FMEA-3)**: Reflex `sequence` macros are capped at `2–6` steps with `skip` continuation and immediate ROI hazard preemption.
* **Global Exploration Loop Escape (FMEA-4)**: 64-bit playfield `dHash` visitation map detects alternating rooms with zero HUD progress.
* **Zero-Shot Hidden-Game Generalization**: Never uses `game_id`, `title`, or `genre`—routes purely from `obs.info["description"]`, `obs.info["controls"]`, and visual pixels.

---

## Repository Structure

```text
Generalist-Gaming-Agent/
├── README.md                                 # Project overview & quickstart (this file)
├── requirements-local.txt                    # Zero-LLM local dependencies (numpy, pillow, playwright)
├── .env.example                              # Template for local Gemma 4 API testing
├── docs/                                     # Detailed architecture, local testing, benchmark & Kaggle guides
│   ├── README.md
│   ├── 01_architecture_and_fmea.md
│   ├── 02_local_setup_and_gemma_api.md
│   ├── 03_benchmarking_and_scoring.md
│   ├── 04_kaggle_deployment_guide.md
│   └── GGA_System_Architecture_Draft_v1.docx
├── gga_agent/                                # Pure Agent Runtime (compiled into Kaggle's agent.py)
│   ├── README.md
│   └── (config, brief_parser, guardrails, scratchpad, system1, slow_path, agent)
├── benchmarks/                               # 5-Genre Local Benchmark Suite, Baselines & Ground-Truth Readers
│   ├── README.md
│   ├── baselines.py                          # idle, random, kaggle_starter, gga_cpu, gga_gemma4
│   ├── local_readers.py                      # Local JS/state readers & [0,1] normalizers (invisible to agent)
│   ├── runner.py                             # Cross-platform Windows/Linux blind multi-agent benchmark runner
│   ├── synthetic_games/grid_2048/            # 5th Genre (Puzzle) HTML5 game with __ggaGroundTruthRead()
│   └── results/                              # Generated Markdown, JSON leaderboards & frame replays
├── dashboard/                                # Interactive Local Performance & Replay Web UI (0 extra deps)
│   ├── README.md
│   ├── server.py                             # Local HTTP API & job runner (http://127.0.0.1:8765)
│   └── static/index.html                     # Charts, replay player with action crosshairs & FMEA cards
├── scripts/                                  # Build & API testing utilities
│   ├── build_kaggle_artifacts.py             # Compiles gga_agent/ -> kaggle_submission/agent.py & notebooks
│   └── test_gemma4_api.py                    # Probe & live headless runner for Gemma 4 multimodal API
├── kaggle_submission/
│   └── agent.py                              # Standalone compiled agent (exact mirror of Kaggle Cell 3)
├── notebooks/
│   ├── README.md
│   ├── 01_local_validation_and_telemetry.ipynb
│   ├── 02_gga_kaggle_submission.ipynb        # <-- THE ONLY FILE UPLOADED TO KAGGLE COMPETITION
│   └── 03_kaggle_offline_vllm_packager.ipynb # Helper notebook to package offline vLLM wheels on Kaggle
├── tests/
│   └── test_architecture_fmea.py             # Fast deterministic FMEA & API v1.3 unit suite (<3 s)
└── DataSet/                                  # Official Kaggle GGA harness & 4 sample games (read-only)
```

---

## Quickstart

### 1. Run Deterministic Unit & FMEA Guardrail Tests (~2 seconds, 0 GB VRAM)
```powershell
pip install -r requirements-local.txt
playwright install chromium
python tests\test_architecture_fmea.py
```

### 2. Test Live Multimodal Slow Path Locally with Gemma 4 API (0 GB VRAM)
Copy `.env.example` to `.env`, add your Google AI Studio `GEMINI_API_KEY`, and run:
```powershell
python scripts\test_gemma4_api.py
python scripts\test_gemma4_api.py --live --game off_line --steps 12
```
*Verified live locally with `gemma-4-31b-it` and `gemma-4-26b-a4b-it` across all 4 official sample genres (`off_line`, `asteroid_capitalist`, `blarglike`, `cavebots`): `48/48` valid actions (`0` refusals), `21–84 ms` fast-path latency, live Ghost Command rejection (`s2_drop`), and active VLM subgoal handoff.*

### 3. Launch the Interactive Performance & Replay Dashboard (Recommended)
```powershell
C:\Users\pakor\miniconda3\python.exe -m dashboard.server --port 8765
```
Open **http://127.0.0.1:8765** in your browser to compare agents across all 5 genres, scrub frame-by-frame gameplay replays with live action crosshairs & latency sparklines, run FMEA tests, and trigger new benchmarks with one click.

### 4. Run the 5-Genre Multi-Agent Benchmark from CLI (`Racing`, `Action`, `Adventure`, `Strategy`, `Puzzle`)
Compare `idle`, `random`, `kaggle_starter`, `gga_cpu`, and `gga_gemma4` head-to-head in strict blind mode:
```powershell
python -m benchmarks.runner --agents idle,random,kaggle_starter,gga_cpu --steps 18
```
Results are saved to `benchmarks/results/latest_benchmark.md` and `benchmarks/results/latest_benchmark.json`.

### 4. Rebuild & Submit to Kaggle
After editing any file in `gga_agent/`:
```powershell
python scripts\build_kaggle_artifacts.py
```
Upload **only** `notebooks/02_gga_kaggle_submission.ipynb` to the Kaggle competition (**Internet = OFF**, **Accelerator = RTX Pro 6000**). See [docs/04_kaggle_deployment_guide.md](./docs/04_kaggle_deployment_guide.md) for attaching offline **Gemma 4 (`gemma-4-26b-a4b-it`)** + `vLLM` wheels.

---

## Documentation Index
* [Architecture, ADRs & FMEA Guardrails](./docs/01_architecture_and_fmea.md)
* [Local Setup & Gemma 4 API Testing](./docs/02_local_setup_and_gemma_api.md)
* [5-Genre Benchmarking & Scoring Methodology](./docs/03_benchmarking_and_scoring.md)
* [Kaggle Offline Deployment Guide (RTX Pro 6000 + Gemma 4)](./docs/04_kaggle_deployment_guide.md)
