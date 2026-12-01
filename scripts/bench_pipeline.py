#!/usr/bin/env python3
"""Pomiar czasu potoku po etapach na kadrach TT (Thien Tan, 39 m).

Użycie: .venv/bin/python scripts/bench_pipeline.py [--limit N] [--out katalog] [--cpu]
Etapy jak w pvdet.pipeline.Analyzer: temperatura, obrazy (termo + RGB), detekcja defektów, detekcja paneli, fuzja.
Wynik: <out>/bench.csv (wiersz na kadr) i <out>/defects.csv (wiersz na defekt).
"""

import argparse
import csv
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pvdet import fusion, panels, registration, yolo  # noqa: E402
from pvdet.io.radiometric import read_temperature  # noqa: E402

FARM = ROOT / "data/vietnam_pv/farm_04_thien_tan"
LIST = FARM / "annotations/thermal_anomaly_obb/frames_reviewed.csv"
FLIGHTS = FARM / "raw_images/altitude_39m_inspection"
CONF = 0.5
STAGES = ["t_temp", "t_img_thermal", "t_img_rgb", "t_defects", "t_panels", "t_fuse"]


def load_models(cpu):
    from ultralytics import YOLO

    nets = [YOLO(str(ROOT / "runs/vn_obb_r90/weights/best.pt")), YOLO(str(ROOT / "runs/panele_y11n/weights/best.pt"))]
    if cpu:
        for n in nets:
            n.to("cpu")
    return nets


def process(net, pnet, path):
    """Zwraca (wiersz czasów/wyników, lista defektów)."""
    r = {}
    t0 = time.perf_counter()
    temp = read_temperature(path)
    t1 = time.perf_counter()
    img = cv2.imread(str(path))
    t2 = time.perf_counter()
    rgb_path = fusion.find_rgb(path)
    rgb = cv2.imread(str(rgb_path)) if rgb_path else None
    t3 = time.perf_counter()
    defects = yolo.detect_obb(net, temp, img, conf=CONF)
    t4 = time.perf_counter()
    boxes = panels.detect(pnet, temp) if defects else []
    if boxes:
        panels.assign(defects, boxes)
    t5 = time.perf_counter()
    r.update(t_temp=t1 - t0, t_img_thermal=t2 - t1, t_img_rgb=t3 - t2, t_defects=t4 - t3, t_panels=t5 - t4, t_fuse=0.0)
    r.update(n_defects=len(defects), n_panels=len(boxes), d_x="", d_y="", ncc="", ncc_prior="", ok="", gps_prior="", fusion_error="")
    if defects and rgb is not None:
        t6 = time.perf_counter()
        try:
            reg = fusion.fuse(path, temp, defects, rgb=rgb)
            r["t_fuse"] = time.perf_counter() - t6
            r.update(d_x=reg["d"][0], d_y=reg["d"][1], ncc=reg["ncc"], ncc_prior=reg["ncc_prior"], ok=int(reg["ok"]))
        except Exception as e:
            r["t_fuse"] = time.perf_counter() - t6
            r["fusion_error"] = str(e)
        try:  # fuse nie zwraca, czy użyto punktu startowego GPS — sprawdzamy osobno
            registration.gps_prior(path, rgb_path)
            r["gps_prior"] = 1
        except (KeyError, ValueError, OSError, subprocess.CalledProcessError):
            r["gps_prior"] = 0
    return r, defects


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=ROOT / "bench_out")
    ap.add_argument("--cpu", action="store_true", help="wymuś CPU")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(LIST, newline="") as f:
        frames = [(r["flight_id"], r["thermal_file"], r["status"]) for r in csv.DictReader(f)]
    if a.limit:
        frames = frames[:a.limit]
    net, pnet = load_models(a.cpu)
    for fl, name, _ in frames[:3]:  # rozgrzewka (nie liczona)
        process(net, pnet, FLIGHTS / fl / name)

    rows, drows = [], []
    for i, (fl, name, status) in enumerate(frames, 1):
        r, defects = process(net, pnet, FLIGHTS / fl / name)
        r["t_total"] = sum(r[k] for k in STAGES)
        rows.append({"name": name, "flight": fl, "status": status, **r})
        for d in defects:
            drows.append({"name": name, "flight": fl, "status": status, "class": d["type"], "score": d["score"],
                          "temp_c": d["temp_c"], "delta_c": d["delta_c"], "reg_ok": r["ok"]})
        if i % 20 == 0:
            print(f"{i}/{len(frames)}", flush=True)

    def dump(path, rs, ms=False):
        if not rs:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            for r in rs:
                w.writerow({k: (f"{v * 1000:.2f}" if ms and k.startswith("t_") else v) for k, v in r.items()})
    dump(a.out / "bench.csv", rows, ms=True)  # czasy w ms
    dump(a.out / "defects.csv", drows)

    with_def = [r for r in rows if r["n_defects"]]
    fused = [r for r in with_def if r["ok"] != ""]
    classes = Counter(d["class"] for d in drows)
    print("\n=== Podsumowanie ===")
    print(f"urządzenie predict: {net.predictor.device} ({'wymuszone --cpu' if a.cpu else 'domyślne ultralytics'})")
    print("UWAGA: pomiar przy obciążonym GPU/CPU (w tle trwa uczenie na MPS) - czasy mogą być zawyżone.")
    print(f"kadrów: {len(rows)}, z defektami: {len(with_def)}, defektów łącznie: {len(drows)}")
    print("defekty wg klasy: " + ", ".join(f"{k}: {v}" for k, v in sorted(classes.items())))
    print(f"{'etap':<16}{'mediana [ms]':>14}{'p90 [ms]':>12}")
    for k in STAGES + ["t_total"]:
        v = [r[k] * 1000 for r in (with_def if k == "t_fuse" else rows)]
        print(f"{k:<16}{pct(v, 50):>14.1f}{pct(v, 90):>12.1f}" + ("   (tylko kadry z defektami)" if k == "t_fuse" else ""))
    print(f"rejestracja ok: {sum(r['ok'] == 1 for r in fused)}/{len(fused)} ({100 * sum(r['ok'] == 1 for r in fused) / max(len(fused), 1):.1f}%)")
    n = [r["ncc"] for r in fused if r["ncc"] != ""]
    print(f"mediana NCC: {pct(n, 50):.3f}")
    print(f"punkt startowy GPS użyty: {sum(r['gps_prior'] == 1 for r in with_def)}/{len(with_def)}")
    print(f"kadrów z błędem fuzji: {sum(bool(r['fusion_error']) for r in rows)}")
    print(f"kadrów z defektami bez RGB: {len(with_def) - len(fused) - sum(bool(r['fusion_error']) for r in rows)}")


if __name__ == "__main__":
    main()
