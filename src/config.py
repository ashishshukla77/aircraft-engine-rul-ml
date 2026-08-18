from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SEED = 42
RUL_CAP = 125
WINDOW_SIZE = 30
STRIDE = 1
VAL_RATIO = 0.20
VARIANCE_THRESHOLD = 1e-8

COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
FEATURE_CANDIDATES = COLUMNS[2:]
