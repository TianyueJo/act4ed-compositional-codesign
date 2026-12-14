#!/usr/bin/env python3
"""Repository-local entry point; no editable installation required."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from skill_codesign.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
