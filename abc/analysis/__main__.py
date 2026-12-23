"""Allows `python abc/analysis <subcommand>` (equivalent to `python abc/analysis/cli.py`)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.cli import main  # noqa: E402

main()
