#!/usr/bin/env python3
"""Rysunek: pary wycinków termo + RGB dla wykrytych defektów (fuzja termo-RGB).

Użycie: .venv/bin/python scripts/fig_fuzja.py [bench_dir] [--png plik.png]
bench_dir: katalog z defects.csv z scripts/bench_pipeline.py. Wynik: thesis/rysunki/fuzja-wycinki.pdf.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pvdet import fusion, yolo  # noqa: E402
from pvdet.io.radiometric import read_temperature  # noqa: E402

FLIGHTS = ROOT / "data/vietnam_pv/farm_04_thien_tan/raw_images/altitude_39m_inspection"
OUT = ROOT / "thesis" / "rysunki" / "fuzja-wycinki.pdf"
MUST = "DJI_20260412085835_0116_T.JPG"
CLASSES = ["SingleHotSpot", "MultiHotSpot", "Bypass"]
MIN_SCORE, N = 0.6, 6


def select(bench):
    with open(Path(bench) / "defects.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "positive" and r["reg_ok"] == "1" and float(r["score"]) >= MIN_SCORE]
    rows.sort(key=lambda r: (-float(r["score"]), r["name"]))
    chosen = []

    def add(r):
        if r and r not in chosen and all(c["name"] != r["name"] for c in chosen):
            chosen.append(r)
    add(next((r for r in rows if r["name"] == MUST), None))
    for c in CLASSES:
        add(next((r for r in rows if r["class"] == c), None))
    for r in rows:
        if len(chosen) >= N:
            break
        add(r)
    return chosen[:N]


def thermal_crop(img, temp, d):
    """Wycinek podglądu termo: ten sam margines co wycinek RGB, obrys modułu i krzyżyk w najgorętszym punkcie."""
    poly = np.asarray(d["poly"], float)
    h, w = temp.shape
    (x1, y1), (x2, y2) = poly.min(0), poly.max(0)
    mx, my = (x2 - x1) * fusion.MARGIN, (y2 - y1) * fusion.MARGIN
    x1, y1, x2, y2 = max(int(x1 - mx), 0), max(int(y1 - my), 0), min(int(x2 + mx), w), min(int(y2 + my), h)
    mask = np.zeros(temp.shape, np.uint8)
    cv2.fillPoly(mask, [poly.round().astype(np.int32)], 1)
    hx, hy = np.unravel_index(np.argmax(np.where(mask > 0, temp, -np.inf)), temp.shape)[::-1]
    crop = img[y1:y2, x1:x2].copy()
    t = max(1, round(min(crop.shape[:2]) / 120))
    cv2.polylines(crop, [(poly - [x1, y1]).round().astype(np.int32)], True, (0, 255, 0), t)
    cv2.drawMarker(crop, (int(hx - x1), int(hy - y1)), (0, 0, 255), cv2.MARKER_CROSS, 6 * t, t)
    return crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", nargs="?", default=str(ROOT / "bench_out"))
    ap.add_argument("--png", type=Path)
    a = ap.parse_args()
    from ultralytics import YOLO

    net = YOLO(str(ROOT / "runs/vn_obb_r90/weights/best.pt"))
    chosen = select(a.bench)
    pairs = []
    for r in chosen:
        path = FLIGHTS / r["flight"] / r["name"]
        temp, img = read_temperature(path), cv2.imread(str(path))
        defects = yolo.detect_obb(net, temp, img, conf=0.5)
        fusion.fuse(path, temp, defects)
        d = min((d for d in defects if d["type"] == r["class"]), key=lambda d: abs(d["score"] - float(r["score"])))
        pairs.append((r, thermal_crop(img, temp, d), fusion.draw_crop(d), d))
        print(f"{r['name']}\t{d['type']}\t{d['score']:.2f}")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 3.9))
    for i, (r, th, rg, d) in enumerate(pairs):
        row, col = divmod(i, 2)
        for ax, im in zip(axes[row, 2 * col:2 * col + 2], (th, rg)):
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.axis("off")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout(h_pad=1.6, w_pad=0.4, rect=(0, 0, 1, 1))
    fig.canvas.draw()
    for i, (r, th, rg, d) in enumerate(pairs):
        row, col = divmod(i, 2)
        p1, p2 = axes[row, 2 * col].get_position(), axes[row, 2 * col + 1].get_position()
        fig.text((p1.x0 + p2.x1) / 2, p1.y1 + 0.005, f"{d['type']}, {d['score']:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=9)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    if a.png:
        fig.savefig(a.png, dpi=150)


if __name__ == "__main__":
    main()
