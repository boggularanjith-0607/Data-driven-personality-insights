from __future__ import annotations

import importlib
import sys
from pathlib import Path


def test_wrapper_entrypoint_exists() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "DDPI.py").exists()
    assert (repo_root / "responses_data.csv").exists()
    assert (repo_root / "app" / "main.py").exists()


def test_app_main_importable() -> None:
    # Importing the wrapper should not execute the legacy ML script.
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    importlib.import_module("app.main")


def test_pipeline_and_streamlit_app_importable() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    importlib.import_module("app.pipeline")
    importlib.import_module("app.streamlit_app")

