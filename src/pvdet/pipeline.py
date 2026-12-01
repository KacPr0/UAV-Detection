"""Wspólny potok analizy kadra: temperatura → detekcja defektów → (opcjonalnie) numeracja paneli."""

from pathlib import Path

import cv2

from pvdet import fusion, hotspots, panels as panels_mod, yolo
from pvdet.io.radiometric import read_temperature


def find_images(folder: Path) -> list[Path]:
    """Kadry termowizyjne: *_R.JPG (FLIR XT2) i *_T.JPG (DJI H20T), rekurencyjnie, wielkość liter rozszerzenia bez znaczenia."""
    return sorted({p for p in folder.rglob("*") if p.is_file() and p.name.upper().endswith(("_R.JPG", "_T.JPG"))})


class Analyzer:
    def __init__(self, model=None, paleta: bool = False, panele=None, prog: float | None = None, rgb: bool = True):
        """model: ścieżka do wag YOLO (None = metoda bazowa); panele: ścieżka do wag detektora paneli."""
        self.paleta, self.rgb = paleta, rgb
        if model:
            from ultralytics import YOLO  # ciężki import tylko gdy potrzebny

            self.net = YOLO(model)
            self.obb = getattr(self.net, "task", None) == "obb"
            self.prog = prog or (0.5 if self.obb else 0.25)  # OBB: przy 0,25 wiele fałszywych alarmów
            self.method = f"model {Path(model).name}{' (OBB)' if self.obb else ''}, conf {self.prog}"
        else:
            self.prog = prog or 4.0
            self.obb = False
            self.net = None
            self.method = f"{self.prog} °C nad tłem"
        self.panel_net = None
        if panele:
            from ultralytics import YOLO

            self.panel_net = YOLO(panele)

    def analyze(self, path: Path) -> dict:
        temp = read_temperature(path)
        if self.net is None:
            spots = hotspots.detect(temp, delta_c=self.prog)
        elif self.obb:
            spots = yolo.detect_obb(self.net, temp, cv2.imread(str(path)), conf=self.prog)
        else:
            spots = yolo.detect(self.net, temp, conf=self.prog, image=cv2.imread(str(path)) if self.paleta else None)
        boxes = panels_mod.detect(self.panel_net, temp) if spots and self.panel_net else []
        if boxes:
            panels_mod.assign(spots, boxes)
        out = {"name": Path(path).name, "temp": temp, "spots": spots, "panels": boxes}
        if self.rgb and spots:
            try:
                out["registration"] = fusion.fuse(path, temp, spots)
            except Exception as e:  # fuzja jest dodatkiem — nie przerywa analizy kadra
                out["registration"], out["fusion_error"] = None, str(e)
        return out
