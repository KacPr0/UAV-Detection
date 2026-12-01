"""Detekcja hotspotów siecią YOLO na mapie temperatur.

Sieć nie dostaje kolorowego podglądu z palety, tylko obraz zbudowany z temperatur:
kanał 0 i 2 — temperatura rozciągnięta do 0–255 w obrębie kadru, kanał 1 — nadwyżka
nad lokalnym tłem (0–10 °C → 0–255), ta sama co w metodzie bazowej.
"""

import cv2
import numpy as np

from pvdet.hotspots import excess_over_background


def encode(temp: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(temp, [1, 99.5])
    t = np.clip((temp - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    e = np.clip(excess_over_background(temp) * 25.5, 0, 255).astype(np.uint8)
    return cv2.merge([t, e, t])


def detect(model, temp: np.ndarray, conf: float = 0.25, image: np.ndarray | None = None) -> list[dict]:
    """Ten sam format wyniku co pvdet.hotspots.detect. `image` zastępuje encode(temp) (np. podgląd z palety)."""
    boxes = model.predict(encode(temp) if image is None else image, conf=conf, verbose=False)[0].boxes
    spots = []
    for (x1, y1, x2, y2), score in zip(boxes.xyxy.tolist(), boxes.conf.tolist()):
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
        region = temp[y1:y2 + 1, x1:x2 + 1]
        spots.append({"type": "hotspot", "bbox": (x1, y1, x2, y2), "score": score,
                      "temp_c": float(region.max()), "delta_c": float(region.max() - np.median(temp))})
    return spots


def detect_obb(model, temp: np.ndarray, image: np.ndarray, conf: float = 0.25) -> list[dict]:
    """Detekcja modelem YOLO-OBB (ramki obrócone, klasy defektów). `image` = podgląd JPEG z kamery.
    Zwraca defekty z kluczami type (nazwa klasy), poly (4×2), bbox (obejmująca, w kadrze), score, temp_c, delta_c."""
    obb = model.predict(image, conf=conf, verbose=False)[0].obb
    if obb is None or len(obb) == 0:
        return []
    polys = np.asarray(obb.xyxyxyxy.cpu().numpy(), float).reshape(-1, 4, 2)
    scores = np.asarray(obb.conf.cpu().numpy(), float).reshape(-1)
    classes = np.asarray(obb.cls.cpu().numpy()).reshape(-1).astype(int)
    h, w = temp.shape
    median = float(np.median(temp))
    defects = []
    for poly, score, c in zip(polys, scores, classes):
        clipped = np.c_[np.clip(poly[:, 0], 0, w - 1), np.clip(poly[:, 1], 0, h - 1)]
        mask = np.zeros(temp.shape, np.uint8)
        cv2.fillPoly(mask, [clipped.round().astype(np.int32)], 1)
        inside = temp[mask > 0]
        if inside.size == 0:  # zdegenerowany wielokąt — najbliższy piksel
            x, y = clipped.mean(0).round().astype(int)
            inside = temp[y:y + 1, x:x + 1].ravel()
        x1, y1 = (int(v) for v in np.floor(clipped.min(0)))
        x2, y2 = (int(v) for v in np.ceil(clipped.max(0)))
        t = float(inside.max())
        defects.append({"type": model.names[int(c)], "poly": poly.tolist(), "bbox": (x1, y1, x2, y2),
                        "score": float(score), "temp_c": t, "delta_c": t - median})
    return defects
