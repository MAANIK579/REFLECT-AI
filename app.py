"""
app.py — Unified entrypoint / fallback shim for ReflectAI.
Allows legacy service configurations targeting 'app.py' to run cleanly via 'run.py'.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run import main

if __name__ == "__main__":
    main()
