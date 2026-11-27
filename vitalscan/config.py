from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
SITE_DIR = ROOT / "site"

SEED = 42
TEST_SIZE = 0.2
TABULAR = ("heart", "kidney", "retinopathy")
