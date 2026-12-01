#!/usr/bin/env python3
"""Rysunek: kadr z ponumerowanymi panelami i hotspotami przypisanymi do paneli (pvdet.report.render).

Użycie: .venv/bin/python scripts/fig_numeracja_paneli.py [kadr_R.JPG]
Model: runs/hotspot_paleta (conf 0,25), panele: runs/panele_y11n. Wynik: thesis/rysunki/numeracja-paneli.jpg.
"""

import sys
from pathlib import Path

import cv2

from pvdet.pipeline import Analyzer

OUT = Path(__file__).parent.parent / "thesis" / "rysunki" / "numeracja-paneli.jpg"
SCALE = 3


def main(path):
    a = Analyzer("runs/hotspot_paleta/weights/best.pt", paleta=True, panele="runs/panele_y11n/weights/best.pt", prog=0.25)
    r = a.analyze(Path(path))
    print(path, len(r["panels"]), "paneli,", len(r["spots"]), "hotspotów", [s["panel"] for s in r["spots"]])
    from pvdet.report import render
    img = render(r["temp"], r["spots"], r["panels"])
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    for i, (x1, y1, x2, y2) in enumerate(r["panels"], 1):
        cx, cy = SCALE * (x1 + x2) // 2, SCALE * (y1 + y2) // 2
        cv2.putText(img, str(i), (cx - 12, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, str(i), (cx - 12, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    for n, sp in enumerate(r["spots"], 1):
        x1, y1, x2, y2 = (SCALE * v for v in sp["bbox"])
        txt = f"hotspot {n} -> panel {sp['panel']}"
        cv2.putText(img, txt, (x2 + 12, y2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (x2 + 12, y2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sorted(Path("data/hf_thermal/raw/Plot_18_50MW").rglob("*_R.JPG"))[0])
