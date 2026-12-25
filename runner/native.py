"""Locations of native libraries that retain upstream package names."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party"

def load_cosmos_packages():
    cosmos = VENDOR / "DreamDojo"
    for path in (cosmos, cosmos / "packages/cosmos-oss", cosmos / "packages/cosmos-cuda"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
