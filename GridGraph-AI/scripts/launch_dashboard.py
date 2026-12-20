#!/usr/bin/env python
"""Launch the Streamlit dashboard."""
import subprocess, sys
from pathlib import Path
sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve().parents[1] / "app" / "Home.py"), *sys.argv[1:]]))
