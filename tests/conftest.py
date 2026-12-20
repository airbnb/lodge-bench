import sys
from pathlib import Path

# Make the `lodge_bench` package importable when running pytest from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
