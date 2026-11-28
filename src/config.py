"""Project-wide constants and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_DIR = DATA / "train"
TEST_DIR = DATA / "test"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
OUTPUTS = ROOT / "outputs"

UTC_TO_PKT_HOURS = 5          # Pakistan has no DST
KW_THRESHOLD = 50.0           # no feeder can draw 50 MW; anything above is kW
TRAIN_GROUP = -1              # "window_id" used for the continuous training history
HIST_DAYS = 7                 # each test window has 7 history days

# Shedding replay rules (Task C)
PICKUP_PER_HOUR = 0.12
PICKUP_K_CAP = 3
CRITICAL_SHED_PENALTY = 30.0
DAILY_LIMIT_HOURS = 6
DAILY_LIMIT_PENALTY = 15.0
MAX_CONSECUTIVE = 2
CONSECUTIVE_PENALTY = 15.0

BLOCKS = {0: (0, 6), 1: (6, 12), 2: (12, 18), 3: (18, 24)}
