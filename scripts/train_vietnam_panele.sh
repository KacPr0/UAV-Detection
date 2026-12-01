#!/usr/bin/env bash
# Douczanie v3: jak v2 (obrót 90°), ale wejście = paleta przerysowana z temperatur paneli.
set -uo pipefail
cd "$(dirname "$0")/.."
R="$PWD/runs"
rm -rf data/vietnam_yolo_panele && PYTHONPATH=src .venv/bin/python scripts/prepare_vietnam_yolo.py data/vietnam_pv data/vietnam_yolo_panele --obrot90 --panele
echo "== uczenie $(date +%H:%M)"
.venv/bin/yolo obb train name=vn_obb_panele data=data/vietnam_yolo_panele/data.yaml model=yolo11n-obb.pt imgsz=640 batch=16 \
  epochs=100 patience=20 device=mps project="$R" exist_ok=True seed=0 hsv_h=0 > "$R/vn_obb_panele.log" 2>&1
echo "   koniec $(date +%H:%M), kod $?"
echo "== test vn_obb_panele"
.venv/bin/yolo obb val model="$R/vn_obb_panele/weights/best.pt" data=data/vietnam_yolo_panele/data.yaml split=test imgsz=640 batch=16 \
  device=mps project="$R" name=vn_obb_panele_test exist_ok=True 2>&1 | tr '\r' '\n' | grep -E "^ +(all|Single|Multi|Bypass)" | tail -4
