"""Lance tous les tests : python -m tests (depuis TOOLS/simu)."""
import sys
import unittest
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

suite = unittest.defaultTestLoader.discover(str(RACINE / "tests"), top_level_dir=str(RACINE))
sys.exit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
