"""Raport HTML z wykrytych anomalii — jeden samodzielny plik z miniaturami w base64."""

import base64
import html
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from pvdet import fusion

COLORS = {"hotspot": (255, 255, 0), "przegrzany obszar": (0, 255, 255),
          "SingleHotSpot": (0, 165, 255), "MultiHotSpot": (0, 0, 255),
          "Bypass": (255, 0, 255), "ModuleOpenCircuit": (0, 255, 0)}  # BGR
DEFAULT_COLOR = (255, 255, 255)


def render(temp: np.ndarray, spots: list[dict], panels=()) -> np.ndarray:
    """Obraz BGR (paleta inferno) z ramkami paneli i numerowanymi ramkami defektów."""
    lo, hi = np.percentile(temp, [1, 99.9])
    img = cv2.applyColorMap(np.clip((temp - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    for x1, y1, x2, y2 in panels:
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)
    for n, s in enumerate(spots, 1):
        x1, y1, x2, y2 = s["bbox"]
        color = COLORS.get(s["type"], DEFAULT_COLOR)
        if "poly" in s:
            cv2.polylines(img, [np.asarray(s["poly"]).round().astype(np.int32)], True, color, 1)
        else:
            cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, 1)
        cv2.putText(img, f"{n} {s['score']:.2f}" if "score" in s else str(n), (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img


def thumbnail(temp: np.ndarray, spots: list[dict], panels=()) -> str:
    return base64.b64encode(cv2.imencode(".jpg", render(temp, spots, panels), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()


def _crop_cell(s: dict) -> str:
    crop = fusion.draw_crop(s)
    if crop is None:
        return "<td>—</td>"
    h, w = crop.shape[:2]
    if w > 320:  # miniatura wyświetlana w 160 px; 2× zapas na ostrość
        crop = cv2.resize(crop, (320, max(1, round(h * 320 / w))), interpolation=cv2.INTER_AREA)
    b64 = base64.b64encode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
    return f"<td><img width='160' src='data:image/jpeg;base64,{b64}'></td>"


def _registration_line(reg: dict | None) -> str:
    if not reg:
        return ""
    dx, dy = reg["d"]
    note = " (niepewna)" if not reg.get("ok", True) else ""
    ncc = f"{reg['ncc']:.2f}".replace(".", ",")
    return f"<p class='reg'>rejestracja RGB: d = ({dx:g}, {dy:g}) px, NCC {ncc}{note}</p>"


def write(path, frames: list[dict], n_analyzed: int, method: str) -> None:
    """frames: [{"name", "thumb", "spots", "registration"?}] — tylko kadry z wykryciami."""
    counts = Counter(s["type"] for f in frames for s in f["spots"])
    counts_txt = " · ".join(f"{html.escape(t)}: {n}" for t, n in counts.items()) or "brak defektów"
    sections = []
    for f in frames:
        with_rgb = any(s.get("rgb_crop") is not None for s in f["spots"])
        rows = "".join(
            f"<tr><td>{n}</td><td>{html.escape(s['type'])}</td><td>{format(s['score'], '.2f') if 'score' in s else '—'}</td><td>{s.get('panel') or '—'}</td><td>{s['temp_c']:.1f}</td><td>+{s['delta_c']:.1f}</td>"
            f"<td>{s['bbox']}</td>{_crop_cell(s) if with_rgb else ''}</tr>" for n, s in enumerate(f["spots"], 1))
        sections.append(
            f"<section><h2>{html.escape(f['name'])}</h2>{_registration_line(f.get('registration'))}"
            f"<img src='data:image/jpeg;base64,{f['thumb']}'>"
            f"<table><tr><th>#</th><th>typ</th><th>pewność</th><th>panel</th><th>maks. °C</th><th>nad tłem °C</th><th>bbox (x1, y1, x2, y2)</th>"
            f"{'<th>RGB</th>' if with_rgb else ''}</tr>{rows}</table></section>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!doctype html><meta charset="utf-8"><title>Raport defektów PV</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:auto;padding:16px}}
section{{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;border-top:1px solid #ccc;padding:12px 0}}
h2{{width:100%;font-size:1rem;margin:0}} .reg{{width:100%;margin:0;font-size:.9rem}} img{{max-width:100%}} td,th{{padding:2px 8px;text-align:left}}</style>
<h1>Raport defektów modułów PV</h1>
<p>{datetime.now():%Y-%m-%d %H:%M} · kadrów: {n_analyzed} · z wykryciami: {len(frames)} ·
{counts_txt} · metoda: {html.escape(method)}</p>
{''.join(sections)}""", encoding="utf-8")
