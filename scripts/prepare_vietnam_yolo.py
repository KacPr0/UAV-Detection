#!/usr/bin/env python3
"""Buduje widok YOLO-OBB zbioru wietnamskiego według podziału autorów „TN19 → pozostałe farmy”
(metadata/splits/frame_label_split_xdomain_tn19_to_others.csv): train/val z TN19, test = TT + TNDL + BIM2.
Pomija kadry „buffer” i „crop” (wycinki z ModuleOpenCircuit) — klasa 3 zostaje w data.yaml, ale bez przykładów.

Obrazy to dowiązania do podglądów *_T.JPG, etykiety są kopiowane. Nazwa: <flight_id>__<plik>, bo w BIM2 nazwy się powtarzają.
--obrot90: do train i val dochodzą kopie obrócone o 90° w prawo. W TN19 rzędy modułów biegną inaczej niż na pozostałych
farmach i bez tego model uczy się orientacji modułu (test na obróconych kadrach: mAP50 0,10 → 0,35).
--panele: zamiast podglądu z kamery obraz przerysowany z temperatur (paleta inferno w zakresie temperatur paneli,
jak eval_vietnam.panel_palette) — w TT ziemia jest cieplejsza od paneli i na podglądzie panele są ciemne.
Użycie: PYTHONPATH=src .venv/bin/python scripts/prepare_vietnam_yolo.py data/vietnam_pv data/vietnam_yolo [--obrot90] [--panele]
"""

import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

FARMS = {"TN19": "farm_01_thuan_nam_19", "BIM2": "farm_02_bim_2", "TNDL": "farm_03_thuan_nam_duc_long", "TT": "farm_04_thien_tan"}


def rot90(label_text: str) -> str:
    """Etykiety OBB po obrocie kadru o 90° w prawo (współrzędne znormalizowane): (x, y) → (1 − y, x)."""
    out = []
    for line in label_text.split("\n"):
        v = line.split()
        if len(v) == 9:
            xy = np.array(v[1:], float).reshape(4, 2)
            out.append(v[0] + " " + " ".join(f"{a:.6f}" for a in np.stack([1 - xy[:, 1], xy[:, 0]], 1).ravel()))
    return "".join(l + "\n" for l in out)


def main(src, out, *flags):
    src, out = Path(src).resolve(), Path(out).resolve()
    imgs = {(p.parent.name, p.name): p for p in src.glob("farm_*/raw_images/*/*/*_T.JPG")}
    done, missing = {}, []
    render = None
    if "--panele" in flags:
        from ultralytics import YOLO
        from pvdet import panels
        from pvdet.io.radiometric import read_temperature
        sys.path.insert(0, str(Path(__file__).parent))
        from eval_vietnam import panel_palette
        pmodel = YOLO(str(Path(__file__).parent.parent / "runs/panele_y11n/weights/best.pt"))

        def render(path):
            temp = read_temperature(path)
            return panel_palette(temp, panels.detect(pmodel, temp))
    for r in csv.DictReader(open(src / "metadata/splits/frame_label_split_xdomain_tn19_to_others.csv")):
        if r["split"] not in ("train", "val", "test"):
            continue
        img = imgs.get((r["flight_id"], r["thermal_file"]))
        lbl = src / FARMS[r["farm"]] / "annotations/thermal_anomaly_obb/labels_yolo_obb" / r["flight_id"] / (Path(r["thermal_file"]).stem + ".txt")
        if img is None or not lbl.exists():
            missing.append(r["flight_id"] + "/" + r["thermal_file"])
            continue
        name = f"{r['flight_id']}__{img.stem}"
        for kind in ("images", "labels"):
            (out / kind / r["split"]).mkdir(parents=True, exist_ok=True)
        link = out / "images" / r["split"] / (name + ".jpg")
        link.unlink(missing_ok=True)
        if render:
            cv2.imwrite(str(link), render(img))
        else:
            link.symlink_to(img)
        shutil.copy(lbl, out / "labels" / r["split"] / (name + ".txt"))
        if "--obrot90" in flags and r["split"] in ("train", "val"):
            cv2.imwrite(str(out / "images" / r["split"] / (name + "_r90.jpg")), cv2.rotate(cv2.imread(str(link)), cv2.ROTATE_90_CLOCKWISE))
            (out / "labels" / r["split"] / (name + "_r90.txt")).write_text(rot90(lbl.read_text()))
        done[r["split"]] = done.get(r["split"], 0) + 1
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: SingleHotSpot\n  1: MultiHotSpot\n  2: Bypass\n  3: ModuleOpenCircuit\n")
    print(done, f"brak {len(missing)}", missing[:5])


if __name__ == "__main__":
    main(*sys.argv[1:])
