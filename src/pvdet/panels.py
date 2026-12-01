"""Detekcja modułów PV i przypisanie do nich defektów.

Model paneli uczono na szarych obrazach termo („biały = ciepło”, zbiór Zenodo), więc dostaje
temperaturę rozciągniętą do odcieni szarości. Moduły numeruje się wierszami, od lewej do prawej.
"""

import cv2
import numpy as np


def gray(temp: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(temp, [1, 99.5])
    g = np.clip((temp - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.merge([g, g, g])


def detect(model, temp: np.ndarray, conf: float = 0.25) -> list[tuple[int, int, int, int]]:
    boxes = [tuple(int(round(v)) for v in b) for b in model.predict(gray(temp), conf=conf, verbose=False)[0].boxes.xyxy.tolist()]
    if not boxes:
        return []
    return order(boxes)


def order(boxes: list[tuple]) -> list[tuple]:
    """Numeracja wierszami od góry, w wierszu od lewej. Wiersz = łańcuch sąsiadów w poziomie, którzy nachodzą
    na siebie w pionie co najmniej w połowie — działa też dla lekko pochylonych rzędów."""
    row = list(range(len(boxes)))

    def find(i):
        while row[i] != i:
            row[i] = i = row[row[i]]
        return i

    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            v = min(a[3], b[3]) - max(a[1], b[1])
            gap = max(a[0], b[0]) - min(a[2], b[2])
            if v > 0.5 * min(a[3] - a[1], b[3] - b[1]) and gap < 0.5 * min(a[2] - a[0], b[2] - b[0]):
                row[find(i)] = find(j)
    rows = {}
    for i, b in enumerate(boxes):
        rows.setdefault(find(i), []).append(b)
    by_y = sorted(rows.values(), key=lambda r: np.mean([(b[1] + b[3]) / 2 for b in r]))
    return [b for r in by_y for b in sorted(r)]


def assign(spots: list[dict], panels: list[tuple]) -> list[dict]:
    """Dopisuje do każdego defektu numer panelu (od 1), w którym leży jego środek; None = poza panelami."""
    for s in spots:
        cx, cy = (s["bbox"][0] + s["bbox"][2]) / 2, (s["bbox"][1] + s["bbox"][3]) / 2
        s["panel"] = next((i for i, (x1, y1, x2, y2) in enumerate(panels, 1) if x1 <= cx <= x2 and y1 <= cy <= y2), None)
    return spots
