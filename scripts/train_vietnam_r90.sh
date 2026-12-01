#!/usr/bin/env bash
# Douczanie v2: jak train_vietnam.sh, ale z kopiami kadrów obróconymi o 90° (orientacja rzędów TN19 ≠ pozostałe farmy).
set -uo pipefail
cd "$(dirname "$0")/.."
R="$PWD/runs"
rm -rf data/vietnam_yolo_r90 && .venv/bin/python -I scripts/prepare_vietnam_yolo.py data/vietnam_pv data/vietnam_yolo_r90 --obrot90
echo "== uczenie $(date +%H:%M)"
.venv/bin/yolo obb train name=vn_obb_r90 data=data/vietnam_yolo_r90/data.yaml model=yolo11n-obb.pt imgsz=640 batch=16 \
  epochs=100 patience=20 device=mps project="$R" exist_ok=True seed=0 hsv_h=0 > "$R/vn_obb_r90.log" 2>&1
echo "   koniec $(date +%H:%M), kod $?"
while pgrep -f zenodo_fetch_pairs >/dev/null; do sleep 60; done
.venv/bin/python -I scripts/link_vietnam_temps.py data/vietnam_pv
.venv/bin/python -I scripts/prepare_vietnam_yolo.py data/vietnam_pv data/vietnam_yolo   # dociąga brakujące kadry testowe TNDL
for m in vn_obb_podglad vn_obb_r90; do
  echo "== test $m"
  .venv/bin/yolo obb val model="$R/$m/weights/best.pt" data=data/vietnam_yolo/data.yaml split=test imgsz=640 batch=16 \
    device=mps project="$R" name=${m}_test exist_ok=True 2>&1 | tr '\r' '\n' | grep -E "^ +(all|Single|Multi|Bypass)" | tail -4
done
