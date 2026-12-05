import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARTIFACTS_READY = (ROOT / "artifacts/model.joblib").exists() and (ROOT / "data/splits/test.parquet").exists()
needs_artifacts = pytest.mark.skipif(not ARTIFACTS_READY,
                                     reason="run `python -m src.data_pipeline && python -m src.train` first")


@pytest.fixture(scope="session")
def base_payload():
    from src.serving.robustness import base_payload as bp
    return bp()
