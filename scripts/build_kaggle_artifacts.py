"""Build standalone Kaggle submission agent.py and synchronized Jupyter notebooks.

Compiles the modular `gga_agent/` package into:
1. `kaggle_submission/agent.py` — single-file standalone competition submission
2. `notebooks/01_local_validation_and_telemetry.ipynb` — Zero-LLM local Windows testbench
3. `notebooks/02_gga_kaggle_submission.ipynb` — copy-pasteable Kaggle RTX Pro 6000 submission notebook
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "gga_agent"
KAGGLE_DIR = REPO_ROOT / "kaggle_submission"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

MODULE_ORDER = (
    "config.py",
    "brief_parser.py",
    "guardrails.py",
    "scratchpad.py",
    "system1.py",
    "slow_path.py",
    "agent.py",
)


def strip_imports_and_docstring(source: str) -> tuple[list[str], str]:
    """Extract external import lines and return module body with internal relative imports removed."""
    tree = ast.parse(source)
    lines = source.splitlines()

    skip_ranges: list[tuple[int, int]] = []
    external_imports: list[str] = []

    # Strip leading module docstring so the bundled file has one unified header
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        node0 = tree.body[0]
        skip_ranges.append((node0.lineno, node0.end_lineno or node0.lineno))

    for node in tree.body:
        if isinstance(node, ast.Import):
            start, end = node.lineno, node.end_lineno or node.lineno
            stmt = " ".join(line.strip() for line in lines[start - 1 : end])
            external_imports.append(stmt)
            skip_ranges.append((start, end))
        elif isinstance(node, ast.ImportFrom):
            start, end = node.lineno, node.end_lineno or node.lineno
            if (node.level or 0) > 0:
                # Relative import within gga_agent -> strip completely
                skip_ranges.append((start, end))
            elif node.module == "__future__":
                skip_ranges.append((start, end))
            else:
                stmt = " ".join(line.strip() for line in lines[start - 1 : end])
                external_imports.append(stmt)
                skip_ranges.append((start, end))

    skip_lines: set[int] = set()
    for s, e in skip_ranges:
        for ln in range(s, e + 1):
            skip_lines.add(ln)

    kept = [line for idx, line in enumerate(lines, start=1) if idx not in skip_lines]
    body = "\n".join(kept).strip()
    return external_imports, body


def compile_standalone_agent() -> str:
    """Bundle gga_agent modules in topological dependency order into a single Python file."""
    std_imports: list[str] = []
    third_party_imports: list[str] = []
    gga_imports: set[str] = set()
    sections: list[str] = []

    for mod_name in MODULE_ORDER:
        src = (PKG_DIR / mod_name).read_text(encoding="utf-8")
        ext_imps, body = strip_imports_and_docstring(src)
        for imp in ext_imps:
            if imp.startswith("from gga.protocol import"):
                names_part = imp.removeprefix("from gga.protocol import").strip().strip("()")
                for tok in names_part.split(","):
                    cleaned = tok.strip()
                    if cleaned:
                        gga_imports.add(cleaned)
            elif "numpy" in imp or "PIL" in imp:
                if imp not in third_party_imports:
                    third_party_imports.append(imp)
            else:
                if imp not in std_imports:
                    std_imports.append(imp)

        sections.append(
            f"# {'=' * 75}\n"
            f"# MODULE: {mod_name}\n"
            f"# {'=' * 75}\n\n"
            f"{body}"
        )

    gga_import_line = f"from gga.protocol import {', '.join(sorted(gga_imports))}"
    bootstrap_gga_path = (
        "def _bootstrap_gga_sys_path() -> None:\n"
        "    \"\"\"Ensure GGA harness is on sys.path (follows /kaggle/input symlinks on Python <=3.12).\"\"\"\n"
        "    from pathlib import Path as _Path\n"
        "    try:\n"
        "        import gga.protocol  # noqa: F401\n"
        "        return\n"
        "    except ImportError:\n"
        "        pass\n"
        "    _cands = []\n"
        "    if os.environ.get('GGA_ROOT'):\n"
        "        _cands.append(_Path(os.environ['GGA_ROOT']))\n"
        "    _cands.extend([\n"
        "        _Path('/kaggle/input/generalist-gaming-agent'),\n"
        "        _Path('/kaggle/input/competitions/generalist-gaming-agent'),\n"
        "        _Path.cwd(),\n"
        "        _Path.cwd() / 'DataSet',\n"
        "        _Path.cwd().parent / 'DataSet',\n"
        "    ])\n"
        "    for _c in _cands:\n"
        "        if (_c / 'gga' / 'protocol.py').is_file():\n"
        "            sys.path.insert(0, str(_c))\n"
        "            return\n"
        "    _inp = _Path('/kaggle/input')\n"
        "    if _inp.is_dir():\n"
        "        for _dp, _dns, _ in os.walk(str(_inp), followlinks=True):\n"
        "            _p = _Path(_dp)\n"
        "            if (_p / 'gga' / 'protocol.py').is_file():\n"
        "                sys.path.insert(0, str(_p))\n"
        "                return\n"
        "            _rel_depth = len(_p.relative_to(_inp).parts)\n"
        "            if _rel_depth >= 4:\n"
        "                _dns[:] = []\n"
        "            else:\n"
        "                _dns[:] = [d for d in _dns if d not in ('assets', 'kit', 'browsers', 'debs', 'wheels', '.git')]\n\n\n"
        "_bootstrap_gga_sys_path()\n"
    )
    if "import sys" not in std_imports:
        std_imports.append("import sys")
    header = (
        '"""Generalist Gaming Agent (GGA) v1.0 — Standalone Competition Submission.\n\n'
        "Asynchronous Dual-System Real-Time Control with Parallel Failure-Memory &\n"
        "Deterministic CPU Guardrails (API v1.3).\n"
        "- Fast Path (System 1): <50 ms CPU reactive visuomotor executor + short preemptible sequences\n"
        "- Deterministic CPU Guardrail Layer: <5 ms RingBuffer, EpochID, pHash Loop Map, HUD Delta\n"
        "- Slow Path (System 2 + Failure Critic): Serialized background queue auto-connecting to\n"
        "  offline vLLM (localhost:8000) on Kaggle RTX Pro 6000 with Zero-LLM CPU fallback.\n"
        '"""\n'
        "from __future__ import annotations\n\n"
        + "\n".join(sorted(std_imports))
        + "\n\n"
        + "\n".join(sorted(third_party_imports))
        + "\n\n"
        + bootstrap_gga_path
        + gga_import_line
        + "\n\n\n"
    )
    compiled = header + "\n\n\n".join(sections) + "\n"
    # Verify syntax via ast.parse before writing
    ast.parse(compiled)
    return compiled


def _md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _notebook(cells: list[dict]) -> str:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(nb, indent=2) + "\n"


def build_local_validation_notebook() -> str:
    cells = [
        _md_cell(
            "# Generalist Gaming Agent (GGA) v1.0 — Local Zero-LLM Validation & Telemetry\n\n"
            "This notebook validates the complete **Asynchronous Dual-System Architecture** locally on a standard CPU-only system (**0 GB VRAM**, no LLM weights loaded):\n"
            "1. **Environment & GGA Harness Check** (`API v1.3`)\n"
            "2. **Zero-Shot Brief & Color-Semantics Parser Audit** (testing with `game_id`, `title`, and `genre` stripped, matching the 28 unseen evaluation games)\n"
            "3. **Deterministic FMEA Guardrail Test Suite** (Ghost Command `epoch_id` rejection under simulated slow-path latency, Memory Poisoning `strike_count` + TTL decay, Reflex `sequence` preemption, pHash Exploration Loop detection, and Hearth gRPC JSON compliance)\n"
            "4. **Live 4-Game Headless Chromium Sweep & Visual Contact Sheets** (`off_line`, `asteroid_capitalist`, `blarglike`, `cavebots`)"
        ),
        _code_cell(
            "import json\n"
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "REPO_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "DATASET_ROOT = REPO_ROOT / 'DataSet'\n"
            "os.environ['GGA_HEADLESS'] = '1'\n\n"
            "for p in (str(REPO_ROOT), str(DATASET_ROOT)):\n"
            "    if p not in sys.path:\n"
            "        sys.path.insert(0, p)\n\n"
            "import numpy as np\n"
            "import PIL\n"
            "from gga import protocol\n"
            "import gga_agent\n\n"
            "print('Repo root     :', REPO_ROOT)\n"
            "print('GGA API ver   :', protocol.API_VERSION)\n"
            "print('NumPy / Pillow:', np.__version__, '/', PIL.__version__)\n"
            "print('Agent package :', gga_agent.__version__)"
        ),
        _md_cell("## 1. Zero-Shot Brief Parser Audit (Simulating Hidden Evaluation Games)"),
        _code_cell(
            "from gga_agent.brief_parser import parse_brief\n\n"
            "games_meta = json.loads((DATASET_ROOT / 'games.json').read_text(encoding='utf-8'))['games']\n"
            "for gid, row in games_meta.items():\n"
            "    # Pass ONLY description and controls (game_id, title, genre are withheld on unseen games)\n"
            "    prof = parse_brief(row['description'], row['controls'])\n"
            "    print(f'=== Sample Game ({gid}) -> Zero-Shot Archetype: {prof.archetype} ===')\n"
            "    print('  Start / Restart :', prof.start_triggers, '->', prof.restart_triggers)\n"
            "    print('  Move / Hotkeys  :', prof.movement_keys, '| hotkeys:', prof.action_hotkeys)\n"
            "    print('  Color Semantics : stay=', prof.stay_colors, 'collect=', prof.collect_colors, 'avoid=', prof.avoid_colors)\n"
            "    print('  Edge Safety     :', prof.avoid_window_edges, '| Turn-based:', prof.is_turn_based)\n"
        ),
        _md_cell("## 2. Run Deterministic FMEA & API v1.3 Guardrail Verification Suite"),
        _code_cell(
            "import unittest\n"
            "from tests.test_architecture_fmea import TestGGAArchitectureFMEA\n\n"
            "suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGGAArchitectureFMEA)\n"
            "runner = unittest.TextTestRunner(verbosity=2)\n"
            "result = runner.run(suite)\n"
            "assert result.wasSuccessful(), 'FMEA verification failed!'"
        ),
        _md_cell(
            "## 3. Run 5-Genre Multi-Agent Blind Benchmark (`Racing`, `Action`, `Adventure`, `Strategy`, `Puzzle`)\n\n"
            "Compares `idle`, `random`, `kaggle_starter`, `gga_cpu` (and optionally `gga_gemma4`) head-to-head on identical seeds with `game_id`/`title`/`genre` stripped."
        ),
        _code_cell(
            "from benchmarks.runner import run_benchmark_suite\n\n"
            "AGENTS = ['idle', 'random', 'kaggle_starter', 'gga_cpu']\n"
            "GAMES = ['off_line', 'asteroid_capitalist', 'blarglike', 'cavebots', 'grid_2048']\n"
            "STEPS_PER_GAME = 18\n\n"
            "bench_payload = run_benchmark_suite(\n"
            "    agents=AGENTS,\n"
            "    games=GAMES,\n"
            "    max_steps=STEPS_PER_GAME,\n"
            "    blind=True,\n"
            ")"
        ),
        _md_cell("## 4. Display Rendered 5-Genre Leaderboard & Latency SLA Table"),
        _code_cell(
            "from IPython.display import Markdown, display\n\n"
            "report_md = (REPO_ROOT / 'benchmarks' / 'results' / 'latest_benchmark.md').read_text(encoding='utf-8')\n"
            "display(Markdown(report_md))"
        ),
        _md_cell(
            "## 5. Optional: Test Real VLM Slow Path Locally via Gemma 4 API (`0 GB VRAM`)\n\n"
            "Put `GEMINI_API_KEY=your_key` in `H:\\Generalist-Gaming-Agent\\.env` (free key from [Google AI Studio](https://aistudio.google.com/apikey)), then run the cell below to test **`gemma-4-26b-a4b-it`** (or **`gemma-4-31b-it`**) as System 2 Planner + Async Failure Critic on real game frames."
        ),
        _code_cell(
            "from scripts.test_gemma4_api import run_api_probe\n"
            "from gga_agent.config import AgentConfig, _load_dotenv_if_present\n\n"
            "_load_dotenv_if_present()\n"
            "gemma_cfg = AgentConfig(slow_backend='gemma_api')\n"
            "run_api_probe(gemma_cfg)"
        ),
    ]
    return _notebook(cells)


def build_kaggle_submission_notebook(compiled_agent_source: str) -> str:
    writefile_cell = "%%writefile /kaggle/working/agent.py\n" + compiled_agent_source.rstrip()

    cells = [
        _md_cell(
            "# Generalist Gaming Agent (GGA) v1.0 — Kaggle Submission Notebook\n\n"
            "**Architecture**: Asynchronous Dual-System Real-Time Controller (`System 1` + `System 2` + `Async Failure Critic` + `Deterministic CPU Guardrails`)\n"
            "- **Target Hardware**: Offline Kaggle Notebook (`NVIDIA RTX Pro 6000`, 96 GB VRAM, 9-hour runtime budget)\n"
            "- **Dual-Mode Resilience**:\n"
            "  - When an offline VLM dataset (e.g. `Qwen2.5-VL-32B-Instruct-AWQ` or `Qwen3-VL-32B`) + `vLLM` is attached, Cell 2 launches a local OpenAI-compatible vLLM server on `127.0.0.1:8000` inside the 15-minute startup window.\n"
            "  - When no VLM dataset is attached yet, the agent automatically activates `HeuristicCVSlowBackend` (0 GB VRAM) so the notebook runs, validates, and produces a valid leaderboard submission immediately."
        ),
        _md_cell("## Cell 1: Offline Environment & Dataset Discovery"),
        _code_cell(
            "import json\n"
            "import os\n"
            "import subprocess\n"
            "import sys\n"
            "import time\n"
            "import urllib.request\n"
            "from pathlib import Path\n\n"
            "IS_KAGGLE = Path('/kaggle/working').is_dir()\n"
            "IS_RERUN = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))\n"
            "WORK_DIR = Path('/kaggle/working') if IS_KAGGLE else Path.cwd()\n\n"
            "def ensure_gga_dataset_on_path() -> Path | None:\n"
            "    \"\"\"Locate the GGA dataset mount (following Kaggle /kaggle/input symlinks) and prepend to sys.path.\"\"\"\n"
            "    direct_candidates = []\n"
            "    if os.environ.get('GGA_ROOT'):\n"
            "        direct_candidates.append(Path(os.environ['GGA_ROOT']))\n"
            "    direct_candidates.extend([\n"
            "        Path('/kaggle/input/generalist-gaming-agent'),\n"
            "        Path('/kaggle/input/competitions/generalist-gaming-agent'),\n"
            "        Path.cwd(),\n"
            "        Path.cwd() / 'DataSet',\n"
            "        Path.cwd().parent / 'DataSet',\n"
            "    ])\n"
            "    found = None\n"
            "    for cand in direct_candidates:\n"
            "        if (cand / 'gga' / 'protocol.py').is_file():\n"
            "            found = cand\n"
            "            break\n\n"
            "    # Note: Path.rglob() does NOT follow directory symlinks on Python <=3.12;\n"
            "    # os.walk(..., followlinks=True) reliably traverses symlinked /kaggle/input mounts.\n"
            "    if found is None and Path('/kaggle/input').is_dir():\n"
            "        inp = Path('/kaggle/input')\n"
            "        for dirpath, dirnames, _ in os.walk(str(inp), followlinks=True):\n"
            "            p = Path(dirpath)\n"
            "            if (p / 'gga' / 'protocol.py').is_file():\n"
            "                found = p\n"
            "                break\n"
            "            if len(p.relative_to(inp).parts) >= 4:\n"
            "                dirnames[:] = []\n"
            "            else:\n"
            "                dirnames[:] = [d for d in dirnames if d not in ('assets', 'kit', 'browsers', 'debs', 'wheels', '.git')]\n\n"
            "    if found is not None:\n"
            "        root_str = str(found)\n"
            "        if root_str in sys.path:\n"
            "            sys.path.remove(root_str)\n"
            "        sys.path.insert(0, root_str)\n"
            "        # Evict any partial/shadowed `gga` module cached before sys.path was updated\n"
            "        loaded = sys.modules.get('gga')\n"
            "        loaded_file = getattr(loaded, '__file__', None)\n"
            "        if loaded is not None and (loaded_file is None or Path(loaded_file).resolve().parent != (found / 'gga').resolve()):\n"
            "            for k in [m for m in list(sys.modules) if m == 'gga' or m.startswith('gga.')]:\n"
            "                sys.modules.pop(k, None)\n"
            "    return found\n\n"
            "GGA_DATASET_DIR = ensure_gga_dataset_on_path()\n"
            "print(f'[GGA Setup] IS_KAGGLE={IS_KAGGLE} | IS_RERUN={IS_RERUN}')\n"
            "print(f'[GGA Setup] GGA_DATASET_DIR={GGA_DATASET_DIR}')\n"
            "if IS_KAGGLE and GGA_DATASET_DIR is None:\n"
            "    mounted = sorted(os.listdir('/kaggle/input')) if Path('/kaggle/input').is_dir() else []\n"
            "    raise FileNotFoundError(\n"
            "        f'Could not find GGA competition dataset under /kaggle/input (currently mounted: {mounted}). '\n"
            "        \"In Kaggle's right sidebar, click '+ Add Input' -> 'Competition Datasets' -> attach 'Generalist Gaming Agent', then re-run.\"\n"
            "    )"
        ),
        _md_cell(
            "## Cell 2: Conditional Offline Wheel Install & vLLM Server Startup (15-Min Startup Budget)\n\n"
            "To enable the VLM slow path on Kaggle, attach any open-weights Vision-Language Model dataset (such as `Qwen2.5-VL-32B-Instruct-AWQ`, `Qwen3-VL-32B`, or `Qwen2.5-VL-7B-Instruct`) under `/kaggle/input`—or set `CUSTOM_VLM_MODEL_PATH` explicitly below. If none is attached, this cell finishes in <1 s and the agent uses its built-in deterministic CV slow-path."
        ),
        _code_cell(
            "# Optional: pin a specific model directory under /kaggle/input/...\n"
            "CUSTOM_VLM_MODEL_PATH = os.environ.get('GGA_VLLM_MODEL_PATH', '')\n"
            "VLLM_PORT = 8000\n"
            "VLLM_STARTUP_TIMEOUT_S = 540  # 9 min max wait (leaves 6 min headroom inside 15-min limit)\n\n"
            "def discover_offline_vlm_dir() -> Path | None:\n"
            "    if CUSTOM_VLM_MODEL_PATH and Path(CUSTOM_VLM_MODEL_PATH).is_dir():\n"
            "        return Path(CUSTOM_VLM_MODEL_PATH)\n"
            "    input_root = Path('/kaggle/input')\n"
            "    if not input_root.is_dir():\n"
            "        return None\n"
            "    for dirpath, dirnames, filenames in os.walk(str(input_root), followlinks=True):\n"
            "        p = Path(dirpath)\n"
            "        if 'config.json' in filenames:\n"
            "            cfg_path = p / 'config.json'\n"
            "            try:\n"
            "                cfg = json.loads(cfg_path.read_text(encoding='utf-8'))\n"
            "                archs = ' '.join(cfg.get('architectures') or [])\n"
            "                mtype = str(cfg.get('model_type') or '').lower()\n"
            "                if any(tok in archs.lower() or tok in mtype for tok in ('gemma4', 'gemma3', 'gemma-4', 'gemma_4', 'paligemma', 'vl', 'vision', 'qwen2_vl', 'qwen2_5_vl', 'qwen3_vl', 'llava', 'internvl', 'pixtral')):\n"
            "                    return p\n"
            "            except Exception:\n"
            "                pass\n"
            "        if len(p.relative_to(input_root).parts) >= 5:\n"
            "            dirnames[:] = []\n"
            "        else:\n"
            "            dirnames[:] = [d for d in dirnames if d not in ('assets', 'kit', 'browsers', 'debs', 'wheels', '.git')]\n"
            "    return None\n\n"
            "# Install offline compressed-tensors wheel from competition kit/ if present\n"
            "if IS_KAGGLE and GGA_DATASET_DIR is not None:\n"
            "    kit_wheels = GGA_DATASET_DIR / 'kit' / 'wheels'\n"
            "    ct_wheels = list(kit_wheels.glob('compressed_tensors*.whl')) if kit_wheels.is_dir() else []\n"
            "    if ct_wheels:\n"
            "        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', str(ct_wheels[0])], check=False)\n\n"
            "vlm_dir = discover_offline_vlm_dir()\n"
            "vllm_proc = None\n\n"
            "def ensure_vllm_installed() -> bool:\n"
            "    try:\n"
            "        import vllm  # noqa: F401\n"
            "        return True\n"
            "    except ImportError:\n"
            "        pass\n"
            "    # Search /kaggle/input (following symlinks) for an attached offline vLLM wheels dataset\n"
            "    inp = Path('/kaggle/input')\n"
            "    if not inp.is_dir():\n"
            "        return False\n"
            "    wheel_dir = None\n"
            "    for dirpath, dirnames, filenames in os.walk(str(inp), followlinks=True):\n"
            "        if any(f.startswith('vllm-') and f.endswith('.whl') for f in filenames):\n"
            "            wheel_dir = Path(dirpath)\n"
            "            break\n"
            "        if len(Path(dirpath).relative_to(inp).parts) >= 4:\n"
            "            dirnames[:] = []\n"
            "    if wheel_dir is None:\n"
            "        return False\n"
            "    print(f'[GGA Startup] Installing offline vLLM wheels from {wheel_dir} ...')\n"
            "    res = subprocess.run(\n"
            "        [sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_dir), '-q', 'vllm'],\n"
            "        check=False,\n"
            "    )\n"
            "    if res.returncode != 0:\n"
            "        return False\n"
            "    try:\n"
            "        import vllm  # noqa: F401\n"
            "        return True\n"
            "    except ImportError:\n"
            "        return False\n\n"
            "if vlm_dir is not None:\n"
            "    has_vllm = ensure_vllm_installed()\n"
            "    if not has_vllm:\n"
            "        print(f'[GGA Startup] Found VLM weights at {vlm_dir}, but no offline vLLM wheels dataset is attached; falling back to HeuristicCVSlowBackend.')\n\n"
            "    if has_vllm:\n"
            "        # Check available GPU VRAM before launching large BF16 models (e.g. during Save & Run All on smaller preview GPUs)\n"
            "        num_gpus, total_vram_gb = 0, 0.0\n"
            "        try:\n"
            "            import torch\n"
            "            num_gpus = torch.cuda.device_count()\n"
            "            total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory for i in range(num_gpus)) / (1024 ** 3)\n"
            "        except Exception:\n"
            "            pass\n"
            "        weights_gb = sum(f.stat().st_size for f in vlm_dir.glob('*.safetensors')) / (1024 ** 3)\n"
            "        print(f'[GGA Startup] Detected {num_gpus} GPU(s) ({total_vram_gb:.1f} GB VRAM) | Model weights: {weights_gb:.1f} GB at {vlm_dir}')\n\n"
            "        if num_gpus == 0 or (weights_gb > 0 and total_vram_gb < weights_gb * 0.92):\n"
            "            print('[GGA Startup] Current session VRAM is smaller than model weights (normal during Save & Run All preview; '\n"
            "                  'Competition Rerun uses 96 GB RTX Pro 6000). Using HeuristicCVSlowBackend for this session.')\n"
            "        else:\n"
            "            log_file = (WORK_DIR / 'vllm_server.log').open('w')\n"
            "            cmd = [\n"
            "                sys.executable, '-m', 'vllm.entrypoints.openai.api_server',\n"
            "                '--host', '127.0.0.1',\n"
            "                '--port', str(VLLM_PORT),\n"
            "                '--model', str(vlm_dir),\n"
            "                '--served-model-name', 'gga-vlm',\n"
            "                '--tensor-parallel-size', str(max(1, num_gpus)),\n"
            "                '--gpu-memory-utilization', '0.82',\n"
            "                '--max-model-len', '8192',\n"
            "                '--limit-mm-per-prompt', 'image=4',\n"
            "                '--trust-remote-code',\n"
            "                '--disable-log-requests',\n"
            "            ]\n"
            "            print(f'[GGA Startup] Launching offline vLLM server for {vlm_dir} ...')\n"
            "            vllm_proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "            t_start = time.monotonic()\n"
            "            ready = False\n"
            "            while (time.monotonic() - t_start) < VLLM_STARTUP_TIMEOUT_S:\n"
            "                if vllm_proc.poll() is not None:\n"
            "                    print('[GGA Startup] vLLM exited early; check /kaggle/working/vllm_server.log. Using HeuristicCVSlowBackend.')\n"
            "                    break\n"
            "                try:\n"
            "                    with urllib.request.urlopen(f'http://127.0.0.1:{VLLM_PORT}/health', timeout=2.0) as r:\n"
            "                        if r.status == 200:\n"
            "                            ready = True\n"
            "                            break\n"
            "                except Exception:\n"
            "                    time.sleep(2.0)\n"
            "            if ready:\n"
            "                os.environ['GGA_VLLM_MODEL'] = 'gga-vlm'\n"
            "                print(f'[GGA Startup] Offline vLLM ready in {time.monotonic() - t_start:.1f}s!')\n"
            "            elif vllm_proc is not None and vllm_proc.poll() is None:\n"
            "                vllm_proc.terminate()\n"
            "                print('[GGA Startup] vLLM timed out; terminated cleanly and falling back to HeuristicCVSlowBackend.')\n"
            "else:\n"
            "    print('[GGA Startup] No offline VLM dataset attached -> running Deterministic CPU Guardrails + HeuristicCVSlowBackend.')"
        ),
        _md_cell("## Cell 3: Write Standalone `/kaggle/working/agent.py`"),
        _code_cell(writefile_cell),
        _md_cell(
            "## Cell 4: Offline Preflight Self-Test (Skipped Automatically During Competition Rerun)\n\n"
            "Verifies multi-game resets, `gga.protocol.validate`, and `GGAInferenceServer` JSON serialization in <1 second before starting the server."
        ),
        _code_cell(
            "import os\n"
            "import sys\n"
            "if not os.environ.get('KAGGLE_IS_COMPETITION_RERUN'):\n"
            "    import importlib.util\n"
            "    import io\n"
            "    import json\n"
            "    import time\n"
            "    from pathlib import Path\n"
            "    from PIL import Image\n\n"
            "    if 'ensure_gga_dataset_on_path' in globals():\n"
            "        ensure_gga_dataset_on_path()\n\n"
            "    agent_path = Path('/kaggle/working/agent.py') if Path('/kaggle/working/agent.py').is_file() else (Path.cwd() / 'agent.py')\n"
            "    spec = importlib.util.spec_from_file_location('preflight_agent', str(agent_path))\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    sys.modules['preflight_agent'] = mod\n"
            "    spec.loader.exec_module(mod)  # Runs _bootstrap_gga_sys_path() automatically even if Cell 1 was skipped!\n\n"
            "    from gga.agent_worker import _action_reply as _worker_action_reply\n"
            "    from gga.protocol import Observation, tools as make_tools, validate\n\n"
            "    test_agent = mod.Agent()\n"
            "    buf = io.BytesIO()\n"
            "    Image.new('RGB', (640, 640), (35, 65, 115)).save(buf, format='JPEG')\n"
            "    sample_jpg = buf.getvalue()\n"
            "    ts = make_tools(640, 640)\n"
            "    obs = Observation(\n"
            "        image=sample_jpg,\n"
            "        elapsed_s=0.2,\n"
            "        info={'description': 'Stay on the green line and avoid orange squares.', 'controls': 'Press Space to start; arrow keys steer.', 'width': 640, 'height': 640, 'remaining_s': 600.0},\n"
            "    )\n"
            "    t0 = time.perf_counter()\n"
            "    act = test_agent.step(obs, ts)\n"
            "    dt_ms = (time.perf_counter() - t0) * 1000.0\n"
            "    validate(act.tool, act.params, 640, 640)\n"
            "    wire = json.loads(_worker_action_reply(act))['action']\n"
            "    test_agent.close()\n"
            "    print(f'[GGA Preflight] PASS | tool={wire[\"tool\"]} | params={wire[\"params\"]} | step_ms={dt_ms:.2f}ms | backend={wire[\"meta\"].get(\"backend\")}')"
        ),
        _md_cell(
            "## Cell 5: Start GGA Competition Inference Server (Unconditional)\n\n"
            "- During **Save & Run All**, this writes the required placeholder `/kaggle/working/submission.parquet` so the **Submit to Competition** button is enabled.\n"
            "- During the **Kaggle Competition Rerun**, this serves all 32 evaluation games sequentially over Hearth gRPC."
        ),
        _code_cell(
            "import importlib.util\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "if 'ensure_gga_dataset_on_path' in globals():\n"
            "    ensure_gga_dataset_on_path()\n"
            "elif Path('/kaggle/working/agent.py').is_file():\n"
            "    _s = importlib.util.spec_from_file_location('_gga_boot', '/kaggle/working/agent.py')\n"
            "    _m = importlib.util.module_from_spec(_s)\n"
            "    sys.modules['_gga_boot'] = _m\n"
            "    _s.loader.exec_module(_m)\n\n"
            "from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer\n\n"
            "server = GGAInferenceServer()\n"
            "server.run()"
        ),
    ]
    return _notebook(cells)


def build_offline_vllm_packager_notebook() -> str:
    cells = [
        _md_cell(
            "# Helper Notebook: Package Offline `vLLM` Wheels for Kaggle GGA\n\n"
            "Run this 1-cell helper notebook **once on Kaggle with `Internet = ON`** (Accelerator: `GPU` or `CPU`—both share the same Linux `x86_64` Python environment):\n"
            "1. Import this notebook onto Kaggle (`File -> Import Notebook`), turn **Internet ON** in the right sidebar, and click **Save Version -> Save & Run All**.\n"
            "2. Once it finishes (~3 minutes), open the saved version's **Output** tab and click **New Dataset** → name it `gga-vllm-offline-wheels`.\n"
            "3. In your main competition notebook (`02_gga_kaggle_submission.ipynb`, where **Internet = OFF**), click **+ Add Input** and attach:\n"
            "   - Your `gga-vllm-offline-wheels` dataset\n"
            "   - **Gemma 4** from Kaggle Models (`+ Add Input -> Models -> Gemma 4`, e.g. `gemma-4-26b-a4b-it` or `gemma-4-31b-it`)\n"
            "4. Cell 2 of `02_gga_kaggle_submission.ipynb` will automatically install `vLLM` from `gga-vllm-offline-wheels` and serve Gemma 4 offline on `127.0.0.1:8000`!"
        ),
        _code_cell(
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "OUT_DIR = Path('/kaggle/working/vllm_wheels')\n"
            "OUT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "print('Python version:', sys.version)\n"
            "cmd = [\n"
            "    sys.executable, '-m', 'pip', 'download',\n"
            "    '--dest', str(OUT_DIR),\n"
            "    'vllm',\n"
            "    'transformers>=4.50.0',\n"
            "    'accelerate',\n"
            "    'qwen-vl-utils',\n"
            "]\n"
            "print('Downloading wheels:', ' '.join(cmd))\n"
            "subprocess.run(cmd, check=True)\n\n"
            "wheels = sorted(OUT_DIR.glob('*.whl'))\n"
            "total_mb = sum(w.stat().st_size for w in wheels) / (1024 * 1024)\n"
            "print(f'Downloaded {len(wheels)} wheel files ({total_mb:.1f} MB) into {OUT_DIR}')\n"
            "for w in wheels[:15]:\n"
            "    print(' -', w.name)"
        ),
    ]
    return _notebook(cells)


def main() -> None:
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    compiled = compile_standalone_agent()
    agent_out = KAGGLE_DIR / "agent.py"
    agent_out.write_text(compiled, encoding="utf-8")
    print(f"Wrote standalone submission agent: {agent_out} ({len(compiled.splitlines())} lines)")

    nb_local = build_local_validation_notebook()
    nb_local_path = NOTEBOOKS_DIR / "01_local_validation_and_telemetry.ipynb"
    nb_local_path.write_text(nb_local, encoding="utf-8")
    print(f"Wrote local validation notebook  : {nb_local_path}")

    nb_kaggle = build_kaggle_submission_notebook(compiled)
    nb_kaggle_path = NOTEBOOKS_DIR / "02_gga_kaggle_submission.ipynb"
    nb_kaggle_path.write_text(nb_kaggle, encoding="utf-8")
    print(f"Wrote Kaggle submission notebook : {nb_kaggle_path}")

    nb_wheels = build_offline_vllm_packager_notebook()
    nb_wheels_path = NOTEBOOKS_DIR / "03_kaggle_offline_vllm_packager.ipynb"
    nb_wheels_path.write_text(nb_wheels, encoding="utf-8")
    print(f"Wrote offline vLLM wheel packager: {nb_wheels_path}")


if __name__ == "__main__":
    main()
