"""Rejestracja RGB ↔ termo dla kamery dwusensorowej (DJI Zenmuse H20T).

Model (za badaniem autorów zbioru wietnamskiego, metadata/registration/README.md): obie kamery mają
wspólną oś, więc część liniowa jest stała — skala z ogniskowych × 1,0094, obrót −0,705°. Ekspozycje RGB
i termo nie są jednoczesne, więc przesunięcie (głównie wzdłuż kierunku lotu, mediana ok. 44 px termo)
zmienia się co kadr. Szukamy go korelacją znormalizowaną modułów gradientu (krawędzie modułów są
widoczne w obu modalnościach, jasność nie). Siatka modułów jest okresowa (ok. 39 px), więc szerokie okno
daje fałszywe dopasowania o jeden rząd; dlatego środek okna przewidujemy z przemieszczenia drona między
ekspozycjami (GPS z EXIF), jak w metodzie M2m autorów, a szukamy tylko w ±18 px wokół niego.

Odwzorowanie piksela termo p na piksel RGB:  r = A · (p − c_t + d) + c_r,  A = s·R(θ).
"""

import json
import subprocess

import cv2
import numpy as np

RGB_PER_THERMAL_FULL = 2.5806 * 1.0094  # px RGB 4056×3040 na px termo (ogniskowe 4,5/13,5 mm, piksele 1,55/12 µm × korekta)
ROT_DEG = -0.705
SEARCH_X, SEARCH_Y = (-10, 16), (-30, 110)  # zakres przesunięcia d w px termo bez GPS
GPS_K, GPS_C = (0.627, 0.591), (2.71, 2.95)  # d ≈ C + K·g; dopasowane na 215 parach autorów (MAD 0,7 / 3,5 px)
WINDOW = (10, 18)  # półszerokość okna wokół przewidywania z GPS (alias siatki ≈ ±39 px)
THERMAL_PX_PER_M = 13.5e-3 / 12e-6  # ogniskowa / rozmiar piksela termo H20T


def gps_prior(thermal_path, rgb_path) -> tuple[float, float]:
    """Przewidywane d z przemieszczenia drona między zdjęciem RGB a termo (EXIF DJI)."""
    tags = ["-GPSLatitude", "-GPSLongitude", "-RelativeAltitude", "-GimbalYawDegree"]
    t, w = ({k: float(v) for k, v in m.items() if k != "SourceFile"}  # tagi XMP DJI przychodzą jako tekst „+89.40”
            for m in json.loads(subprocess.run(["exiftool", "-j", "-n", *tags, str(thermal_path), str(rgb_path)],
                                               check=True, capture_output=True, text=True).stdout))
    d_n = (t["GPSLatitude"] - w["GPSLatitude"]) * 111320
    d_e = (t["GPSLongitude"] - w["GPSLongitude"]) * 111320 * np.cos(np.deg2rad(t["GPSLatitude"]))
    yaw = np.deg2rad(t["GimbalYawDegree"])
    px = THERMAL_PX_PER_M / t["RelativeAltitude"]
    g = ((d_e * np.cos(yaw) - d_n * np.sin(yaw)) * px, -(d_e * np.sin(yaw) + d_n * np.cos(yaw)) * px)  # (w prawo, w dół kadru)
    return GPS_C[0] + GPS_K[0] * g[0], GPS_C[1] + GPS_K[1] * g[1]


def _edges(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _norm(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def affine(rgb_width: int, thermal_shape, d=(0.0, 0.0), rgb_shape=None) -> np.ndarray:
    """Macierz 2×3: piksel termo → piksel RGB."""
    h, w = thermal_shape
    rh, rw = rgb_shape if rgb_shape else (rgb_width * 3040 / 4056, rgb_width)
    s = RGB_PER_THERMAL_FULL * rgb_width / 4056
    t = np.deg2rad(ROT_DEG)
    a = s * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    c_t, c_r = np.array([w / 2, h / 2]), np.array([rw / 2, rh / 2])
    return np.hstack([a, (c_r + a @ (np.asarray(d, float) - c_t))[:, None]])


def warp_rgb(rgb: np.ndarray, thermal_shape, d=(0.0, 0.0)) -> np.ndarray:
    """Obraz RGB przeniesiony do układu kadru termo (H×W termo)."""
    h, w = thermal_shape
    m = affine(rgb.shape[1], thermal_shape, d, rgb.shape[:2])
    return cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)


def register(thermal: np.ndarray, rgb: np.ndarray, prior=None) -> dict:
    """thermal: temperatura lub obraz termo (H×W), rgb: obraz BGR, prior: przewidywane d (gps_prior).
    Zwraca d oraz ncc dla d i dla d = prior (lub 0)."""
    h, w = thermal.shape[:2]
    if prior is None:
        (x0, x1), (y0, y1), prior = SEARCH_X, SEARCH_Y, (0, 0)
    else:
        (x0, x1), (y0, y1) = ((int(round(c - r)), int(round(c + r))) for c, r in zip(prior, WINDOW))
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    # płótno RGB obejmujące wszystkie przesunięcia: jego piksel (u, v) = punkt termo (u + x0, v + y0)
    m = affine(rgb.shape[1], (h, w), (x0, y0), rgb.shape[:2])
    canvas = cv2.warpAffine(gray, m, (w + x1 - x0, h + y1 - y0), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
    score = cv2.matchTemplate(_edges(_norm(canvas)), _edges(_norm(thermal)), cv2.TM_CCOEFF_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(score)
    return {"d": (float(u + x0), float(v + y0)), "ncc": float(best), "ncc_prior": float(score[int(round(prior[1])) - y0, int(round(prior[0])) - x0])}


def thermal_box_to_rgb(box, reg: dict, thermal_shape, rgb_shape) -> tuple[int, int, int, int]:
    """Ramka (x1, y1, x2, y2) z kadru termo → obejmująca ramka w obrazie RGB."""
    x1, y1, x2, y2 = box
    m = affine(rgb_shape[1], thermal_shape, reg["d"], rgb_shape)
    pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], float) @ m.T
    return tuple(int(round(v)) for v in (*pts.min(0), *pts.max(0)))
