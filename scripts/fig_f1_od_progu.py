#!/usr/bin/env python3
"""Rysunek: P, R i F1 w funkcji progu pewności dla czterech wariantów sieci (Plot_18, dopasowanie łagodne).

Użycie: .venv/bin/python scripts/fig_f1_od_progu.py [data/hf_thermal/raw/Plot_18_50MW]
Zapisuje thesis/rysunki/f1-od-progu.csv i f1-od-progu.pdf. Dopasowanie jak w eval_hotspots.py.
"""

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from eval_hotspots import gt_boxes, overlaps
from pvdet import yolo
from pvdet.io.radiometric import read_temperature

OUT = Path(__file__).parent.parent / "thesis" / "rysunki"
VARIANTS = [  # nazwa, wagi, paleta
    ("YOLO11n, temperatury, 640", "runs/hotspot_y11n/weights/best.pt", False),
    ("YOLO11n, paleta, 640", "runs/hotspot_paleta/weights/best.pt", True),
    ("YOLO11n, temperatury, 1024", "runs/hotspot_y11n_1024/weights/best.pt", False),
    ("YOLO11s, temperatury, 640", "runs/hotspot_y11s/weights/best.pt", False),
]
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 13)]


def main(raw):
    jsons = sorted(j for j in Path(raw).rglob("*.json") if j.with_suffix(".JPG").exists())
    with ThreadPoolExecutor(8) as ex:
        temps = list(ex.map(lambda j: read_temperature(j.with_suffix(".JPG")), jsons))
    gts = [gt_boxes(j) for j in jsons]
    imgs = [cv2.imread(str(j.with_suffix(".JPG"))) for j in jsons]
    rows = []
    for name, weights, pal in VARIANTS:
        net = YOLO(weights)
        for t in THRESHOLDS:
            tp = n = hit = 0
            for temp, gt, img in zip(temps, gts, imgs):
                det = [s["bbox"] for s in yolo.detect(net, temp, conf=t, image=img if pal else None)]
                n += len(det)
                tp += sum(any(overlaps(d, g) for g in gt) for d in det)
                hit += sum(any(overlaps(d, g) for d in det) for g in gt)
            p, r = tp / max(n, 1), hit / sum(map(len, gts))
            rows.append((name, t, n, p, r, 2 * p * r / max(p + r, 1e-9)))
            print(rows[-1], flush=True)
    with open(OUT / "f1-od-progu.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wariant", "prog", "wykrycia", "precyzja", "czulosc", "f1"])
        w.writerows((a, f"{b:.2f}", c, f"{d:.4f}", f"{e:.4f}", f"{g:.4f}") for a, b, c, d, e, g in rows)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42})
    comma = FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharex=True, sharey=True)
    styles = [("#1b6ca8", "o", "-"), ("#d1495b", "s", "-"), ("#2e8b57", "^", "--"), ("#6a4c93", "D", "--")]
    for ax, (idx, title) in zip(axes, [(5, "$F_1$"), (3, "Precyzja $P$"), (4, "Czułość $R$")]):
        for (name, *_), (c, m, ls) in zip(VARIANTS, styles):
            pts = [r for r in rows if r[0] == name and r[2] > 0]  # bez progów, przy których sieć nic nie zwraca
            ax.plot([r[1] for r in pts], [r[idx] for r in pts], color=c, marker=m, ls=ls, ms=3.5, lw=1.2, label=name)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Próg pewności")
        ax.grid(alpha=0.3, lw=0.5)
        ax.xaxis.set_major_formatter(comma)
        ax.yaxis.set_major_formatter(comma)
        ax.set_xticks([0.05, 0.2, 0.4, 0.6])
        ax.set_ylim(0.0, 1.0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "f1-od-progu.pdf")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/hf_thermal/raw/Plot_18_50MW")
