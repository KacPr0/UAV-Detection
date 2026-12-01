#!/usr/bin/env python3
"""Rysunek: kadry testowe z detekcjami TP (zielone), FP (czerwone) i FN (niebieskie) na tle palety.

Użycie: .venv/bin/python scripts/fig_przyklady_detekcji.py [data/hf_thermal/raw/Plot_18_50MW] [liczba_kadrów]
Model: runs/hotspot_paleta, conf 0,10; reguła dopasowania jak w eval_hotspots.py. Wynik: thesis/rysunki/przyklady-detekcji.pdf.
"""

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from eval_hotspots import gt_boxes, overlaps
from pvdet import yolo
from pvdet.io.radiometric import read_temperature

OUT = Path(__file__).parent.parent / "thesis" / "rysunki"
CONF = 0.10
GREEN, RED, BLUE = "#00e000", "#ff2020", "#2090ff"


def classify(path):
    gt = gt_boxes(path.with_suffix(".json"))
    img = cv2.imread(str(path.with_suffix(".JPG")))
    det = [s["bbox"] for s in yolo.detect(NET, read_temperature(path.with_suffix(".JPG")), conf=CONF, image=img)]
    tp = [d for d in det if any(overlaps(d, g) for g in gt)]
    fp = [d for d in det if d not in tp]
    fn = [g for g in gt if not any(overlaps(d, g) for d in det)]
    return img, tp, fp, fn


def main(raw, n=3):
    global NET
    NET = YOLO("runs/hotspot_paleta/weights/best.pt")
    jsons = sorted(j for j in Path(raw).rglob("*.json") if j.with_suffix(".JPG").exists())
    cands = []
    for j in jsons:
        img, tp, fp, fn = classify(j)
        if tp and fp and fn:
            cands.append((min(len(tp), len(fp), len(fn)) * 10 - abs(len(tp) + len(fp) + len(fn) - 9), j.name, img, tp, fp, fn))
    cands.sort(key=lambda c: -c[0])
    chosen = cands[:n]
    print([(c[1], len(c[3]), len(c[4]), len(c[5])) for c in chosen])

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(chosen), figsize=(7.0, 2.9 if len(chosen) > 1 else 4))
    axes = [axes] if len(chosen) == 1 else axes
    for ax, (_, name, img, tp, fp, fn) in zip(axes, chosen):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for boxes, c in ((fn, BLUE), (fp, RED), (tp, GREEN)):
            for x1, y1, x2, y2 in boxes:
                ax.add_patch(Rectangle((x1 - 4, y1 - 4), x2 - x1 + 8, y2 - y1 + 8, fill=False, ec=c, lw=1.0))
        ax.set_title(f"TP {len(tp)}, FP {len(fp)}, FN {len(fn)}", fontsize=9)
        ax.axis("off")
    fig.legend([Line2D([], [], color=c, lw=1.5) for c in (GREEN, RED, BLUE)],
               ["trafione (TP)", "fałszywe (FP)", "pominięte (FN)"], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "przyklady-detekcji.pdf", dpi=300)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/hf_thermal/raw/Plot_18_50MW", int(sys.argv[2]) if len(sys.argv) > 2 else 3)
