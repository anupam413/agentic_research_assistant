from pathlib import Path

import pytest

from ara.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path):
    c = load_config(ROOT / "configs" / "mock.yaml")
    c.index_dir = str(tmp_path / "index")
    return c


@pytest.fixture
def state(cfg):
    from ara.server import AppState

    return AppState(cfg)
