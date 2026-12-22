import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict_area import predict_area


class RoadAI:
    def analyze(self, latitude, longitude, bounds=None):
        return predict_area(
            latitude,
            longitude,
            bounds
        )
