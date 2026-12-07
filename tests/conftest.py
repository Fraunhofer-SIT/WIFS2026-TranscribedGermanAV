import sys
from pathlib import Path

# Tests import run.py, common.py and methods/ from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
