"""Wspólny potok analizy kadra: temperatura → detekcja defektów → (opcjonalnie) numeracja paneli."""

from pathlib import Path

import cv2

from pvdet import hotspots, panels as panels_mod, yolo
from pvdet.io.radiometric import read_temperature


def find_images(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*_R.JPG"))


class Analyzer:
    def __init__(self, model=None, paleta: bool = False, panele=None, prog: float | None = None):
        """model: ścieżka do wag YOLO (None = metoda bazowa); panele: ścieżka do wag detektora paneli."""
        self.paleta = paleta
        if model:
            from ultralytics import YOLO  # ciężki import tylko gdy potrzebny

            self.prog = prog or 0.25
            self.net = YOLO(model)
            self.method = f"model {Path(model).name}, conf {self.prog}"
        else:
            self.prog = prog or 4.0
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
        else:
            spots = yolo.detect(self.net, temp, conf=self.prog, image=cv2.imread(str(path)) if self.paleta else None)
        boxes = panels_mod.detect(self.panel_net, temp) if spots and self.panel_net else []
        if boxes:
            panels_mod.assign(spots, boxes)
        return {"name": Path(path).name, "temp": temp, "spots": spots, "panels": boxes}
