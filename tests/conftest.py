import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from localocr.config import Config  # noqa: E402
from localocr.core.pipeline import OCRPipeline  # noqa: E402

SAMPLES = Path(__file__).parent / "samples"


@pytest.fixture(scope="session")
def samples() -> Path:
    if not (SAMPLES / "clean_id.png").exists():
        from tests import make_samples  # pragma: no cover
        make_samples.main()
    return SAMPLES


@pytest.fixture(scope="session")
def base_cfg() -> Config:
    cfg = Config()
    cfg.data_dir = str(ROOT / "data_test")
    return cfg


@pytest.fixture(scope="session")
def pipeline(base_cfg) -> OCRPipeline:
    return OCRPipeline(base_cfg)


@pytest.fixture(scope="session")
def results(pipeline, samples):
    """Hasil OCR sekali per sampel (OCR itu lambat; dipakai bersama banyak tes)."""
    cache = {}

    def get(name: str):
        if name not in cache:
            cache[name] = pipeline.process_file(samples / name)
        return cache[name]
    return get
