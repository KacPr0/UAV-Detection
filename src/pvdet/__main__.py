"""Użycie: pvdet analizuj FOLDER [-o raport.html] [--prog 4.0] [--model best.pt [--paleta]] [--panele panele.pt] [--bez-rgb]"""

import argparse
from pathlib import Path

from pvdet import report
from pvdet.pipeline import Analyzer, find_images


def main():
    ap = argparse.ArgumentParser(prog="pvdet", description="Detekcja defektów modułów PV na kadrach termowizyjnych (R-JPEG).")
    ap.add_argument("polecenie", choices=["analizuj"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("raport.html"))
    ap.add_argument("--prog", type=float, default=None, help="metoda bazowa: nadwyżka nad tłem w °C (domyślnie 4); z --model: pewność (domyślnie 0,25)")
    ap.add_argument("--model", type=Path, help="wagi YOLO (best.pt); bez tej opcji — metoda bazowa")
    ap.add_argument("--paleta", action="store_true", help="model uczony na kolorowym podglądzie z pliku R-JPEG (najlepszy wariant)")
    ap.add_argument("--panele", type=Path, help="wagi YOLO detektora paneli — numery paneli w raporcie")
    ap.add_argument("--bez-rgb", action="store_true", help="wyłącz fuzję z RGB (zdjęcie *_W.JPG obok *_T.JPG)")
    a = ap.parse_args()

    images = find_images(a.folder)
    if not images:
        ap.error(f"brak plików *_R.JPG / *_T.JPG w {a.folder}")
    an = Analyzer(a.model, a.paleta, a.panele, a.prog, rgb=not a.bez_rgb)
    frames = []
    for n, path in enumerate(images, 1):
        r = an.analyze(path)
        if r["spots"]:
            frames.append({"name": str(path.relative_to(a.folder)), "thumb": report.thumbnail(r["temp"], r["spots"], r["panels"]),
                           "spots": r["spots"], "registration": r.get("registration")})
        print(f"\r{n}/{len(images)}", end="", flush=True)
    report.write(a.out, frames, len(images), an.method)
    print(f"\nRaport: {a.out.resolve()}")


if __name__ == "__main__":
    main()
