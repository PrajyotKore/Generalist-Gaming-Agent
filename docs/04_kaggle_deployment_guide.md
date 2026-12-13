# Kaggle Offline Deployment Guide (NVIDIA RTX Pro 6000, 96 GB VRAM)

You only upload **one notebook** to compete: `notebooks/02_gga_kaggle_submission.ipynb`. All modules in `gga_agent/` are compiled directly into Cell 3 (`%%writefile /kaggle/working/agent.py`).

---

## Stage A: Submit Baseline Today (Zero Extra Weights Needed)

Verify your end-to-end submission pipeline and get your first Public Leaderboard score immediately:

1. Go to the competition **Code** tab: https://kaggle.com/competitions/generalist-gaming-agent/code
2. Click **New Notebook** (automatically mounts the competition dataset under `/kaggle/input/...`).
3. Click **File → Import Notebook** and upload `notebooks/02_gga_kaggle_submission.ipynb`.
4. Confirm right-sidebar settings:
   - **Internet**: `OFF` (required by competition rules)
   - **Input**: `Generalist Gaming Agent` competition dataset is attached
5. Click **Save Version → Save & Run All**. Verify the log shows:
   - `[GGA Setup] GGA_DATASET_DIR=/kaggle/input/...`
   - `[GGA Preflight] PASS | tool=press_key | ...`
   - `[GGA InferenceServer] Not a rerun; wrote placeholder /kaggle/working/submission.parquet`
6. Open the finished version in the **Version Viewer** and click **Submit to Competition**. Kaggle reruns the notebook across all 32 games (~6 hours until leaderboard score appears).

---

## Stage B: Enable Offline Gemma 4 (or Qwen-VL) on Kaggle's 96 GB RTX Pro 6000

Because competition notebooks run with **Internet = OFF**, `vLLM` wheels and model weights must be attached as offline Kaggle inputs.

### Step 1 — Package Offline `vLLM` Wheels Once (~3 minutes)
> **Important**: Kaggle blocks turning Internet ON when the competition's **RTX Pro 6000** accelerator is selected. Create this helper notebook outside the competition tab (or switch Accelerator to `GPU T4 x2` / `None`).

1. Open a standalone notebook at https://www.kaggle.com/code → **+ New Notebook**.
2. Set **Accelerator = `GPU T4 x2`** (or `None`) and **Internet = `ON`**.
3. Import `notebooks/03_kaggle_offline_vllm_packager.ipynb` and click **Save Version → Save & Run All**.
4. Open the finished version's **Output** tab → click **New Dataset** → name it **`gga-vllm-offline-wheels`**.

### Step 2 — Attach Gemma 4 + Wheels to Your Competition Notebook
1. Open your competition notebook (`02_gga_kaggle_submission.ipynb`) with **Accelerator = `RTX Pro 6000`** and **Internet = `OFF`**.
2. Click **+ Add Input** and attach:
   - **Datasets**: `gga-vllm-offline-wheels`
   - **Models**: **Gemma 4** → Framework: **`Transformers`** → Variation:
     - **`gemma-4-26b-a4b-it`** *(Recommended #1: ~52 GB BF16, MoE with 4B active params → ~0.8–1.5 s per VLM call with 30+ GB KV-cache headroom)*
     - **`gemma-4-31b-it`** *(Alternative #2: ~62 GB BF16 dense, deeper reasoning)*
     - **`gemma-4-12b-it`** *(Alternative #3: ~24 GB BF16, fastest cold start)*
3. Click **Save Version → Save & Run All**, then **Submit to Competition**.

---

## Built-In Kaggle Safety Guards in `02_gga_kaggle_submission.ipynb`

* **Symlink-Safe `/kaggle/input` Discovery**: Uses `os.walk(..., followlinks=True)` because `Path.rglob()` skips Kaggle's symlinked mount directories on Python ≤ 3.12.
* **15-Minute Startup Budget Guard**: Caps `vLLM` readiness polling at `9 minutes` (`540 s`), leaving 6 minutes of safety margin before Kaggle's 15-minute startup timeout.
* **Preview-GPU VRAM Guard**: Checks `torch.cuda` total VRAM against `.safetensors` disk size before starting `vLLM`. If a non-rerun `Save & Run All` preview session lacks VRAM, it gracefully writes `submission.parquet` using `HeuristicCVSlowBackend` and boots `vLLM` automatically during the 96 GB RTX Pro 6000 rerun.
* **Automatic Offline Fallback**: If `vLLM` ever crashes or times out mid-run, `VLLMSlowBackend` seamlessly falls back per call to `HeuristicCVSlowBackend`—never crashing the gRPC inference server.
