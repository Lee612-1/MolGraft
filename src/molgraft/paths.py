"""Canonical paths and model registry for MolGraft.

All local model and data paths can be overridden via environment variables:
  - MOLGRAFT_ROOT: project root directory (defaults to repository root)
  - MOLGRAFT_MODELS_DIR: base directory for local model weights (defaults to <root>/models)
  - MOLGRAFT_QWEN3_PATH / MOLGRAFT_QWEN25_PATH / MOLGRAFT_LLAMA31_PATH / MOLGRAFT_GEMMA3_PATH
  - MOLGRAFT_UNIMOL_DIR / MOLGRAFT_MOLECULESTM_DIR / MOLGRAFT_MOLFORMER_PATH
"""
from pathlib import Path
import os


def get_project_root() -> Path:
    env = os.environ.get("MOLGRAFT_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2]


MODELS_DIR = Path(os.environ.get("MOLGRAFT_MODELS_DIR", str(get_project_root() / "models")))

LLM_REGISTRY = {
    "qwen3_8b": {
        "family": "qwen3",
        "path": os.environ.get("MOLGRAFT_QWEN3_PATH", "Qwen/Qwen3-8B"),
        "num_layers": 36,
        "hidden_size": 4096,
        "supports_thinking": True,
    },
    "qwen25_7b": {
        "family": "qwen25",
        "path": os.environ.get("MOLGRAFT_QWEN25_PATH", "Qwen/Qwen2.5-7B-Instruct"),
        "num_layers": 28,
        "hidden_size": 3584,
        "supports_thinking": False,
    },
    "llama31_8b": {
        "family": "llama3",
        "path": os.environ.get("MOLGRAFT_LLAMA31_PATH", "meta-llama/Llama-3.1-8B-Instruct"),
        "num_layers": 32,
        "hidden_size": 4096,
        "supports_thinking": False,
    },
    "gemma3_12b": {
        "family": "gemma3",
        "path": os.environ.get("MOLGRAFT_GEMMA3_PATH", "google/gemma-3-12b-it"),
        "num_layers": 48,
        "hidden_size": 3840,
        "supports_thinking": False,
    },
}

ENCODER_PATHS = {
    "unimol_v1_dir": os.environ.get("MOLGRAFT_UNIMOL_DIR", str(MODELS_DIR / "unimol_v1")),
    "moleculestm_dir": os.environ.get("MOLGRAFT_MOLECULESTM_DIR", str(MODELS_DIR / "moleculestm")),
    "molformer_xl": os.environ.get("MOLGRAFT_MOLFORMER_PATH", "ibm/MoLFormer-XL-both-10pct"),
}
