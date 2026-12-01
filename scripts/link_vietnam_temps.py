#!/usr/bin/env python3
"""Dowiązuje temperatury z derived/thermal_temperature_celsius/<lot>/<kadr>.npz obok zdjęć *_T.JPG
zbioru wietnamskiego, żeby pvdet.io.radiometric.read_temperature je znalazł.

Użycie: .venv/bin/python -I scripts/link_vietnam_temps.py data/vietnam_pv
"""

import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
n = 0
for jpg in root.glob("farm_*/raw_images/*/*/*_T.JPG"):
    src = root / "derived/thermal_temperature_celsius" / jpg.parent.name / (jpg.stem + ".npz")
    dst = jpg.with_suffix(".npz")
    if src.exists() and not dst.exists():
        dst.symlink_to(src)
        n += 1
print(f"dowiązano {n}")
