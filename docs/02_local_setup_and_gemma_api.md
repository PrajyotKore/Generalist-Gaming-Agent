# Local Setup, Zero-LLM Verification & Gemma 4 API Testing

This repository is engineered so you can build, test, and benchmark **100% of the Dual-System architecture on a basic Windows laptop (0 GB GPU VRAM)** before uploading a single self-contained notebook to Kaggle.

---

## 1. Prerequisites & Environment Setup (Windows)

Requires Python 3.11+ (e.g., Miniconda Python 3.12):

```powershell
pip install -r requirements-local.txt
playwright install chromium
```

> **Windows Harness Note**: Kaggle's `gga/runner.py` uses Linux-only primitives (`xvfb-run`, `os.pipe` `pass_fds`, `os.killpg`). Our cross-platform benchmark runner (`benchmarks/runner.py`) wraps `gga.game.Game` directly with `GGA_HEADLESS=1` so all games run natively on Windows without modifying `DataSet/`.

---

## 2. Fast Deterministic FMEA Unit Tests (~2 seconds, No Browser, No GPU)

Run this after any edit to `gga_agent/`:

```powershell
C:\Users\pakor\miniconda3\python.exe tests\test_architecture_fmea.py
```

Verifies all 7 suites:
1. Zero-shot brief & color-semantics parser across all 4 official sample games (with `game_id`/`title`/`genre` stripped)
2. FMEA-1 Ghost Command `epoch_id` rejection under simulated 350 ms slow-path latency
3. FMEA-2 Memory Poisoning strike escalation (`1 -> 2+`) and TTL decay
4. FMEA-3 Reflex `sequence` cap, `skip` continuation, and ROI hazard preemption
5. FMEA-4 Perceptual-hash global exploration loop detection
6. Multi-game sequential state resets, `reload` recovery, and GGA API `v1.3` JSON wire compliance
7. `GemmaAPISlowBackend` multimodal REST payload, header auth, and thought-part filtering

---

## 3. Testing the Real Multimodal Slow Path Locally with Gemma 4 API (0 GB VRAM)

Because Google AI Studio hosts the open-weights multimodal **Gemma 4** models directly via API, you can test real System 2 + Failure Critic vision-language reasoning locally without a GPU:

1. Copy `.env.example` to `.env` in the repository root and insert your Google AI Studio key (https://aistudio.google.com/apikey):
   ```ini
   GEMINI_API_KEY=AIza...your_key_here...
   GGA_GEMMA_MODEL=gemma-4-26b-a4b-it   # or gemma-4-31b-it
   ```
   *(Your `.env` file is listed in `.gitignore` and is **never** bundled into `kaggle_submission/agent.py` or Kaggle notebooks.)*

2. **Quick Multimodal System 2 + Failure Critic Probe (~3 s)**:
   ```powershell
   C:\Users\pakor\miniconda3\python.exe scripts\test_gemma4_api.py
   ```

3. **Live Headless Game with CPU System 1 (~25 ms) + Async Gemma 4 Slow Path**:
   ```powershell
   C:\Users\pakor\miniconda3\python.exe scripts\test_gemma4_api.py --live --game off_line --steps 12
   C:\Users\pakor\miniconda3\python.exe scripts\test_gemma4_api.py --live --game asteroid_capitalist --steps 12
   C:\Users\pakor\miniconda3\python.exe scripts\test_gemma4_api.py --live --game blarglike --steps 12
   C:\Users\pakor\miniconda3\python.exe scripts\test_gemma4_api.py --live --game cavebots --steps 12
   ```

### Recommended Gemma 4 API Models
| Model ID | Architecture | Typical Cloud Latency (`MINIMAL` thinking) | Best Use |
| :--- | :--- | :--- | :--- |
| `gemma-4-26b-a4b-it` | 26B MoE (4B active params) | ~1.8–3.1 s | Fastest async System 2 & Failure Critic cadence |
| `gemma-4-31b-it` | 31B Dense | ~2.8–4.5 s | Deepest visual reasoning on complex UI/strategy screens |

---

## 4. Rebuilding Kaggle Artifacts After Local Edits

Whenever you modify any file in `gga_agent/`:

```powershell
C:\Users\pakor\miniconda3\python.exe scripts\build_kaggle_artifacts.py
```

This compiles `gga_agent/` in topological dependency order into:
* `kaggle_submission/agent.py` — standalone single-file submission agent
* `notebooks/01_local_validation_and_telemetry.ipynb` — local interactive validation notebook
* `notebooks/02_gga_kaggle_submission.ipynb` — self-contained Kaggle submission notebook
* `notebooks/03_kaggle_offline_vllm_packager.ipynb` — helper notebook to package offline `vLLM` wheels on Kaggle
