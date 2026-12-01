#!/usr/bin/env python3
"""Pobiera ze zbioru wietnamskiego (Zenodo, CC BY 4.0) same pary zdjęć *_T.JPG / *_W.JPG wybranej farmy,
czytając zip-y przez HTTP Range (bez fotogrametrii). Spis plików: MANIFEST.csv z rekordu 24282238.

Użycie: .venv/bin/python -I scripts/zenodo_fetch_pairs.py data/vietnam_pv/MANIFEST.csv farm_04_thien_tan data/vietnam_pv [--termo]
--termo: tylko zdjęcia termo (*_T.JPG). Zdjęcia RGB są od razu zmniejszane 2× (4056×3040 → 2028×1520, ~1 MB zamiast ~9 MB).
Wznawialne: istniejące pliki są pomijane.
"""

import concurrent.futures as cf
import csv
import importlib.util
import os
import subprocess
import sys

import cv2

spec = importlib.util.spec_from_file_location("hf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_fetch_annotated.py"))
hf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf)
hf.CHUNK = 16 << 20  # zdjęcie RGB ok. 9 MB → zwykle jedno zapytanie na plik (limit zapytań Zenodo)

RECORDS = {"R2": 23942651, "R3": 23942696, "R4": 23942722, "R5": 23942747}  # rekordy Zenodo z częściami zip


def fetch(job):
    dst = job[3]
    if not os.path.isfile(dst):
        hf.fetch(job)
    elif not dst.endswith("_W.JPG") or os.path.getsize(dst) < 3_000_000:  # duży W = przerwano przed zmniejszeniem
        return
    if dst.endswith("_W.JPG"):
        img = cv2.imread(dst)
        if img.shape[1] > 2100:
            tmp = dst[:-4] + ".small.jpg"
            cv2.imwrite(tmp, cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
            # OpenCV gubi EXIF/XMP (GPS, kąty gimbala) — potrzebne do rejestracji RGB↔termo
            subprocess.run(["exiftool", "-q", "-overwrite_original", "-TagsFromFile", dst, "-all:all", "-ImageWidth=", "-ImageHeight=", tmp], check=True)
            os.replace(tmp, dst)


def main(manifest, farm, out, *flags):
    out = os.path.abspath(out)
    kinds = ("_T.JPG",) if "--termo" in flags else ("_T.JPG", "_W.JPG")
    rows = [r for r in csv.DictReader(open(manifest)) if r["path"].startswith(farm + "/") and r["path"].endswith(kinds)]
    by_zip = {}
    for r in rows:
        by_zip.setdefault((r["record"], r["archive"]), {})[r["path"]] = int(r["size_bytes"])
    jobs = []
    for (rec, archive), wanted in by_zip.items():
        url = f"https://zenodo.org/records/{RECORDS[rec]}/files/{archive}?download=1"
        for i in hf.zipfile.ZipFile(hf.RangeFile(url)).infolist():
            path = next((p for p in wanted if i.filename.endswith(p)), None)  # w zipie może być prefiks katalogu
            if path:
                dst = os.path.abspath(os.path.join(out, path))
                if os.path.commonpath([out, dst]) != out:  # ścieżki z archiwum to dane z zewnątrz
                    raise ValueError(f"Niebezpieczna ścieżka w {archive}: {i.filename}")
                jobs.append((url, i.filename, i.file_size, dst))
    print(f"{len(jobs)} z {len(rows)} plików", flush=True)
    with cf.ThreadPoolExecutor(2) as ex:
        for n, _ in enumerate(ex.map(fetch, jobs), 1):
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
