"""Përgatitja e përbashkët për testet.

Kodi i ESA-s (src/esa_udp.py) e kërkon databazën te ./data/spoc/scheduling/,
prandaj testet ekzekutohen nga rrënja e projektit dhe src/ shtohet te sys.path.
"""
import os
import sys
from pathlib import Path

RRENJA = Path(__file__).resolve().parent.parent
os.chdir(RRENJA)
sys.path.insert(0, str(RRENJA / "src"))
