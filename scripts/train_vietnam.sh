#!/usr/bin/env bash
# Douczanie na zbiorze wietnamskim (TN19 → test TT): YOLO11n-OBB, 4 klasy, wejście = podgląd z kamery.
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f zenodo_fetch_pairs >/dev/null; do sleep 60; done
echo "pobieranie zakończone $(date +%H:%M)"; tail -1 data/vietnam_pv/fetch_tn19.log
.venv/bin/python -I scripts/link_vietnam_temps.py data/vietnam_pv
rm -rf data/vietnam_yolo && .venv/bin/python -I scripts/prepare_vietnam_yolo.py data/vietnam_pv data/vietnam_yolo
R="$PWD/runs"
echo "== uczenie $(date +%H:%M)"
.venv/bin/yolo obb train name=vn_obb_podglad data=data/vietnam_yolo/data.yaml model=yolo11n-obb.pt imgsz=640 batch=16 \
  epochs=100 patience=20 device=mps project="$R" exist_ok=True seed=0 hsv_h=0 > "$R/vn_obb_podglad.log" 2>&1
echo "   koniec $(date +%H:%M), kod $?"
.venv/bin/yolo obb val model="$R/vn_obb_podglad/weights/best.pt" data=data/vietnam_yolo/data.yaml split=test imgsz=640 batch=16 \
  device=mps project="$R" name=vn_obb_podglad_test exist_ok=True > "$R/vn_obb_podglad_test.log" 2>&1
grep -A6 " all " "$R/vn_obb_podglad_test.log" | tail -7
