#!/usr/bin/env python3
"""Ocena detektora hotspotów na oznaczonych kadrach termo zbioru wietnamskiego (bez douczania).

Etykiety to obrócone ramki (OBB) obejmujące cały moduł, a nasz detektor zaznacza sam gorący punkt,
więc dopasowanie jest na poziomie modułu: moduł z etykietą jest wykryty, gdy środek którejkolwiek
detekcji leży w jego ramce; detekcja jest trafna, gdy jej środek leży w ramce jakiegoś modułu z etykietą.

Wejście sieci (--wejscie):
  podglad  – JPEG z kamery (paleta DJI rozciągnięta na cały kadr, z ziemią),
  temp     – mapa temperatur zakodowana jak w pvdet.yolo.encode (model uczony na temperaturach),
  panele   – paleta inferno rozciągnięta na zakres temperatur samych paneli (wykrytych modelem paneli).

Użycie: .venv/bin/python scripts/eval_vietnam.py farm_04_thien_tan --wejscie panele --model runs/hotspot_paleta/weights/best.pt
        .venv/bin/python scripts/eval_vietnam.py farm_04_thien_tan --bazowa
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from pvdet import hotspots, panels, yolo
from pvdet.io.radiometric import read_temperature

ROOT = Path("data/vietnam_pv")
CLASSES = ["SingleHotSpot", "MultiHotSpot", "Bypass", "ModuleOpenCircuit"]
THRESHOLDS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


def load_gt(label_file: Path, shape) -> list[tuple[int, np.ndarray]]:
    h, w = shape
    out = []
    for line in label_file.read_text().split("\n"):
        v = line.split()
        if len(v) == 9:
            out.append((int(v[0]), (np.array(v[1:], float).reshape(4, 2) * (w, h)).astype(np.float32)))
    return out


def panel_palette(temp, boxes):
    mask = np.zeros(temp.shape, bool)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = True
    vals = temp[mask] if mask.sum() > 1000 else temp
    lo, hi = np.percentile(vals, 1), np.percentile(vals, 99.9) + 3.0  # zapas, żeby hotspot nie był przycięty
    g = np.clip((temp - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("farm")
    ap.add_argument("--model")
    ap.add_argument("--wejscie", choices=["podglad", "temp", "panele"], default="podglad")
    ap.add_argument("--panele-model", default="runs/panele_y11n/weights/best.pt")
    ap.add_argument("--bazowa", action="store_true")
    ap.add_argument("--zapisz", help="katalog na kadry z naniesionymi wynikami")
    a = ap.parse_args()

    ann = ROOT / a.farm / "annotations/thermal_anomaly_obb"
    imgs = {(p.parent.name, p.name): p for p in (ROOT / a.farm / "raw_images").glob("*/*/*_T.JPG")}
    from ultralytics import YOLO
    if not a.bazowa:
        model = YOLO(a.model)
    pmodel = YOLO(a.panele_model) if a.wejscie == "panele" else None

    frames = []  # (status, gt, [(cx, cy, score)])
    for r in csv.DictReader(open(ann / "frames_reviewed.csv")):
        path = imgs[(r["flight_id"], r["thermal_file"])]
        temp = read_temperature(path)
        gt = load_gt(ann / "labels_yolo_obb" / r["flight_id"] / (path.stem + ".txt"), temp.shape)
        pboxes = panels.detect(pmodel, temp) if pmodel else []
        if a.bazowa:
            spots = [s | {"score": s["delta_c"]} for s in hotspots.detect(temp, delta_c=2.0)]
        else:
            img = {"podglad": lambda: cv2.imread(str(path)), "temp": lambda: None,
                   "panele": lambda: panel_palette(temp, pboxes)}[a.wejscie]()
            spots = yolo.detect(model, temp, conf=0.01, image=img)
        pred = [((s["bbox"][0] + s["bbox"][2]) / 2, (s["bbox"][1] + s["bbox"][3]) / 2, s["score"]) for s in spots]
        frames.append((r["status"], gt, pred))
        if a.zapisz and gt:
            out = Path(a.zapisz)
            out.mkdir(parents=True, exist_ok=True)
            vis = img if not a.bazowa and img is not None else cv2.imread(str(path))
            vis = vis.copy()
            cv2.polylines(vis, [g.astype(np.int32) for _, g in gt], True, (255, 255, 0), 1)
            for (x, y, sc), s in zip(pred, spots):
                if sc >= (0.1 if not a.bazowa else 4.0):
                    cv2.rectangle(vis, s["bbox"][:2], s["bbox"][2:], (0, 255, 0), 1)
            cv2.imwrite(str(out / (r["flight_id"] + "_" + path.stem + ".jpg")), vis)

    ths = [2, 3, 4, 5, 6, 8] if a.bazowa else THRESHOLDS
    n_gt = sum(len(g) for _, g, _ in frames)
    print(f"{len(frames)} kadrów ({sum(s == 'positive' for s, _, _ in frames)} z defektami), {n_gt} modułów z etykietą")
    print("próg   P      R      F1     FP/kadr bez defektów   R per klasa")
    for th in ths:
        tp_gt = np.zeros(len(CLASSES))
        all_gt = np.zeros(len(CLASSES))
        tp_pred = n_pred = fp_neg = 0
        for status, gt, pred in frames:
            pred = [p for p in pred if p[2] >= th]
            hit = [any(cv2.pointPolygonTest(g, (float(x), float(y)), False) >= 0 for g in [poly for _, poly in gt]) for x, y, _ in pred]
            tp_pred += sum(hit)
            n_pred += len(pred)
            if status != "positive":
                fp_neg += len(pred)
            for c, poly in gt:
                all_gt[c] += 1
                tp_gt[c] += any(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y, _ in pred)
        p = tp_pred / max(n_pred, 1)
        rec = tp_gt.sum() / max(all_gt.sum(), 1)
        f1 = 2 * p * rec / max(p + rec, 1e-9)
        per = " ".join(f"{CLASSES[c][:6]} {tp_gt[c] / all_gt[c]:.2f}" for c in range(len(CLASSES)) if all_gt[c])
        n_neg = sum(s != "positive" for s, _, _ in frames)
        print(f"{th:<5}  {p:.3f}  {rec:.3f}  {f1:.3f}  {fp_neg / max(n_neg, 1):.2f}                 {per}")


if __name__ == "__main__":
    main()
