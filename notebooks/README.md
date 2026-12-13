# `notebooks/` — Local Validation & Kaggle Submission Notebooks

All three notebooks in this directory are generated and kept synchronized automatically by `scripts/build_kaggle_artifacts.py`.

| Notebook | Where to Run | Internet | Purpose |
| :--- | :--- | :---: | :--- |
| **`01_local_validation_and_telemetry.ipynb`** | Local Windows PC | Optional (for Gemma 4 API cell) | Interactive local testbench: brief parser audit, 8-test FMEA guardrail suite, 5-genre benchmark sweep, and optional Gemma 4 API live probe. |
| **`02_gga_kaggle_submission.ipynb`** | **Kaggle Competition** | **OFF** | **The ONLY notebook you submit to Kaggle.** Auto-discovers `/kaggle/input` symlinks, optionally installs offline `vLLM` wheels & boots **Gemma 4** (`gemma-4-26b-a4b-it`) on RTX Pro 6000, writes `/kaggle/working/agent.py`, runs a <1 s preflight check, and starts `GGAInferenceServer().run()`. |
| **`03_kaggle_offline_vllm_packager.ipynb`** | Standalone Kaggle Notebook (`kaggle.com/code`) | **ON** (`CPU` or `T4 x2`) | Run once outside the competition tab to download Linux `vLLM` wheels and save them as a reusable Kaggle Dataset (`gga-vllm-offline-wheels`). |

> **Do not hand-edit Cell 3 of `02_gga_kaggle_submission.ipynb`**: Make changes inside `gga_agent/` and run `python scripts\build_kaggle_artifacts.py` so the local modules, unit tests, `kaggle_submission/agent.py`, and notebooks never drift out of sync.
