# `dashboard/` — Local Performance, Replay & FMEA Web UI

Zero-dependency local web console (uses Python standard library `http.server` + pure HTML/CSS/SVG/Canvas) for inspecting your agent's live scores, latency SLA, action overlays, and FMEA guardrails.

## Launch

```powershell
C:\Users\pakor\miniconda3\python.exe -m dashboard.server --port 8765
```

Then open **http://127.0.0.1:8765** in your browser.

## Features
* **Overview KPIs**: Best agent mean `[0, 1]` score (+ lift vs. Official Kaggle Starter), fast-path `p95 step_ms` vs `130 ms` grid SLA, action schema reliability, and System 2 accepted vs. Ghost Commands dropped.
* **5-Genre Comparison Chart & Leaderboard**: Toggle between `Horizon [0, 1]`, `Raw Score`, and `p95 Latency (ms)` across `Racing`, `Action`, `Adventure`, `Strategy`, and `Puzzle`.
* **Interactive Replay Theater**: Step-by-step JPEG frame playback with live pointer crosshairs, held-key HUD overlays, synchronized score & `130 ms` latency sparklines, Gemma 4 / System 2 rationales, and active `BoundedFailureScratchpad` rules.
* **In-Browser Runner & FMEA Panel**: Launch multi-agent benchmarks, probe Gemma 4 API, or execute all 8 deterministic FMEA unit tests with one click.
