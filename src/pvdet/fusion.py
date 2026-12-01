"""Fuzja termo + RGB: przeniesienie defektów wykrytych na termowizji na zdjęcie RGB tej samej ekspozycji.

RGB nie ma etykiet, więc nie ma tu osobnego detektora RGB — dla każdego defektu dostajemy jego obrys
i wycinek na zdjęciu RGB oraz położenie najgorętszego punktu. Wycinek pokazuje, czy przegrzanie ma
widoczną przyczynę (zabrudzenie, odchody ptaków, cień, pęknięcie), czy na module nic nie widać.

Para RGB to zdjęcie *_W.JPG obok *_T.JPG (nazewnictwo DJI H20T); stałe rejestracji są dla tej kamery.
"""

import subprocess
from pathlib import Path

import cv2
import numpy as np

from pvdet import registration

MARGIN = 0.25  # margines wycinka RGB względem rozmiaru obrysu
MIN_NCC = 0.2  # poniżej — rejestracji nie ufamy (oznaczenie w wyniku, nie odrzucenie)


def find_rgb(thermal_path) -> Path | None:
    """Zdjęcie RGB tej samej ekspozycji: DJI_<czas>_<nr>_T.JPG ↔ DJI_<czas ± 1 s>_<nr>_W.JPG (H20T zapisuje
    oba pliki z tym samym numerem, ale znacznik czasu w nazwie może różnić się o sekundę)."""
    p = Path(thermal_path)
    same = p.with_name(p.name.replace("_T.", "_W."))
    if same != p and same.exists():
        return same
    parts = p.stem.split("_")
    if len(parts) != 4 or parts[3] != "T" or not parts[1].isdigit():
        return None
    cands = [c for c in p.parent.glob(f"{parts[0]}_*_{parts[2]}_W{p.suffix}") if c.stem.split("_")[1].isdigit()]
    return min(cands, key=lambda c: abs(int(c.stem.split("_")[1]) - int(parts[1])), default=None)


def _poly(defect: dict) -> np.ndarray:
    if "poly" in defect:
        return np.asarray(defect["poly"], float)
    x1, y1, x2, y2 = defect["bbox"]
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)


def to_rgb(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.c_[points, np.ones(len(points))] @ m.T


def fuse(thermal_path, temp: np.ndarray, defects: list[dict], rgb: np.ndarray | None = None) -> dict | None:
    """Dopisuje do każdego defektu: rgb_poly (4×2, px RGB), rgb_hot (x, y), rgb_crop (BGR).
    Zwraca wynik rejestracji ({"d", "ncc", "ncc_prior", "ok"}) albo None, gdy brak zdjęcia RGB."""
    rgb_path = find_rgb(thermal_path)
    if rgb is None:
        if rgb_path is None:
            return None
        rgb = cv2.imread(str(rgb_path))
    try:
        prior = registration.gps_prior(thermal_path, rgb_path) if rgb_path else None
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError):  # brak GPS w EXIF albo brak exiftool — szersze okno bez punktu startowego
        prior = None
    reg = registration.register(temp, rgb, prior)
    reg["ok"] = reg["ncc"] >= MIN_NCC
    m = registration.affine(rgb.shape[1], temp.shape, reg["d"], rgb.shape[:2])
    h, w = rgb.shape[:2]
    for d in defects:
        poly = _poly(d)
        mask = np.zeros(temp.shape, np.uint8)
        cv2.fillPoly(mask, [poly.round().astype(np.int32)], 1)
        hot = np.unravel_index(np.argmax(np.where(mask > 0, temp, -np.inf)), temp.shape)[::-1]
        q = to_rgb(poly, m)
        d["rgb_poly"] = q.round(1).tolist()
        d["rgb_hot"] = tuple(to_rgb(np.array([hot], float), m)[0].round(1))
        (x1, y1), (x2, y2) = q.min(0), q.max(0)
        mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
        x1, y1 = max(int(x1 - mx), 0), max(int(y1 - my), 0)
        x2, y2 = min(int(x2 + mx), w), min(int(y2 + my), h)
        d["rgb_crop"] = rgb[y1:y2, x1:x2].copy() if x2 > x1 and y2 > y1 else None
        d["rgb_crop_origin"] = (x1, y1)
    return reg


def draw_crop(defect: dict) -> np.ndarray | None:
    """Wycinek RGB z obrysem modułu i krzyżykiem w miejscu najgorętszego punktu."""
    crop = defect.get("rgb_crop")
    if crop is None:
        return None
    crop = crop.copy()
    o = np.array(defect["rgb_crop_origin"], float)
    t = max(1, round(min(crop.shape[:2]) / 120))
    cv2.polylines(crop, [(np.array(defect["rgb_poly"]) - o).round().astype(np.int32)], True, (0, 255, 0), t)
    x, y = (np.array(defect["rgb_hot"]) - o).round().astype(int)
    cv2.drawMarker(crop, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 6 * t, t)
    return crop
