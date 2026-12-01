#!/usr/bin/env bash
# Powtórki v2 (obrót 90°) z innymi ziarnami — rozrzut wyników. Czeka, aż skończy się inne uczenie.
set -uo pipefail
cd "$(dirname "$0")/.."
R="$PWD/runs"
while pgrep -f "yolo obb train" >/dev/null; do sleep 60; done
for s in 1 2; do
  echo "== seed $s $(date +%H:%M)"
  .venv/bin/yolo obb train name=vn_obb_r90_s$s data=data/vietnam_yolo_r90/data.yaml model=yolo11n-obb.pt imgsz=640 batch=16 \
    epochs=100 patience=20 device=mps project="$R" exist_ok=True seed=$s deterministic=True hsv_h=0 > "$R/vn_obb_r90_s$s.log" 2>&1
  .venv/bin/yolo obb val model="$R/vn_obb_r90_s$s/weights/best.pt" data=data/vietnam_yolo/data.yaml split=test imgsz=640 batch=16 \
    device=mps project="$R" name=vn_obb_r90_s${s}_test exist_ok=True 2>&1 | tr '\r' '\n' | grep -E "^ +(all|Single|Multi|Bypass)" | tail -4
done
