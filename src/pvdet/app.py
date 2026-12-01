"""Aplikacja desktopowa (PySide6) do analizy kadrów termowizyjnych: pvdet-gui."""

import sys
import time
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from pvdet import fusion, report
from pvdet.pipeline import Analyzer, find_images

REPO = Path(__file__).parents[2]
METODY = [("YOLO – paleta (zalecane)", "runs/hotspot_paleta/weights/best.pt"),
          ("YOLO – temperatury", "runs/hotspot_y11n/weights/best.pt"),
          ("Metoda bazowa", None),
          ("YOLO-OBB – klasy defektów (H20T)", "runs/vn_obb_r90/weights/best.pt")]
PANELE = "runs/panele_y11n/weights/best.pt"


class Worker(QObject):
    progress = Signal(int, int)
    frame = Signal(object, dict)  # ścieżka, wynik Analyzer.analyze (tylko kadry z wykryciami)
    done = Signal(int)  # liczba przeanalizowanych kadrów
    failed = Signal(str)

    def __init__(self, images, **opts):
        super().__init__()
        self.images, self.opts, self.stop = images, opts, False

    def run(self):
        n = 0
        try:
            an = Analyzer(**self.opts)
            self.method = an.method
            for n, path in enumerate(self.images, 1):
                if self.stop:
                    n -= 1
                    break
                r = an.analyze(path)
                if r["spots"]:
                    self.frame.emit(path, r)
                self.progress.emit(n, len(self.images))
            self.done.emit(n)
        except Exception as e:  # np. brak wag, brak exiftool
            self.failed.emit(f"{type(e).__name__}: {e}")


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Detekcja defektów PV")
        self.resize(1280, 800)
        self.results, self.n_done, self.method, self.t0, self.thread, self.worker = [], 0, "", 0.0, None, None
        self.pix = None

        self.folder = QLineEdit(placeholderText="folder z kadrami *_R.JPG / *_T.JPG")
        self.metoda = QComboBox()
        self.metoda.addItems([m for m, _ in METODY])
        self.wagi = QLineEdit()
        self.prog_label = QLabel()
        self.prog = QDoubleSpinBox()
        self.prog.setDecimals(2)
        self.rgb_cb = QCheckBox("Fuzja z RGB (gdy jest zdjęcie *_W.JPG)")
        self.rgb_cb.setChecked(True)
        self.panele_cb = QCheckBox("Numeruj panele")
        self.panele = QLineEdit(str(REPO / PANELE))
        self.start, self.stop = QPushButton("Analizuj"), QPushButton("Przerwij")
        self.stop.setEnabled(False)
        self.save = QPushButton("Zapisz raport HTML")
        self.save.setEnabled(False)
        self.bar = QProgressBar()

        def row(*w):
            h = QHBoxLayout()
            for x in w:
                h.addWidget(x)
            return h

        def browse(label, slot):
            b = QPushButton(label)
            b.clicked.connect(slot)
            return b

        side = QVBoxLayout()
        for lay in (row(QLabel("Folder:"), self.folder, browse("…", self.pick_folder)),
                    row(QLabel("Metoda:"), self.metoda),
                    row(QLabel("Wagi:"), self.wagi, browse("…", lambda: self.pick_file(self.wagi))),
                    row(self.prog_label, self.prog),
                    row(self.rgb_cb), row(self.panele_cb), row(self.panele, browse("…", lambda: self.pick_file(self.panele))),
                    row(self.start, self.stop)):
            side.addLayout(lay)
        side.addWidget(self.bar)
        self.lista = QListWidget()
        side.addWidget(self.lista, 1)
        side.addWidget(self.save)
        left = QWidget()
        left.setLayout(side)
        left.setMaximumWidth(420)

        self.preview = QLabel("Wybierz kadr z listy")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(200, 150)
        self.tabela = QTableWidget(0, 7)
        self.tabela.setHorizontalHeaderLabels(["#", "typ", "pewność", "panel", "maks. °C", "nad tłem °C", "bbox (x1, y1, x2, y2)"])
        self.tabela.setEditTriggers(QTableWidget.NoEditTriggers)
        self.crop = QLabel("Wycinek RGB")
        self.crop.setAlignment(Qt.AlignCenter)
        self.crop.setWordWrap(True)
        self.crop.setMinimumWidth(320)
        self.crop_pix = None
        dol = QSplitter()
        dol.addWidget(self.tabela)
        dol.addWidget(self.crop)
        dol.setStretchFactor(0, 1)
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.preview)
        right.addWidget(dol)
        right.setSizes([520, 240])

        root = QSplitter()
        root.addWidget(left)
        root.addWidget(right)
        root.setStretchFactor(1, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Gotowy")

        self.metoda.currentIndexChanged.connect(self.zmiana_metody)
        self.start.clicked.connect(self.analizuj)
        self.stop.clicked.connect(self.przerwij)
        self.save.clicked.connect(self.zapisz)
        self.lista.currentRowChanged.connect(self.pokaz)
        self.tabela.currentCellChanged.connect(lambda row, *_: self.pokaz_wycinek(row))
        self.zmiana_metody()

    def zmiana_metody(self):
        w = METODY[self.metoda.currentIndex()][1]
        self.wagi.setEnabled(w is not None)
        self.wagi.setText(str(REPO / w) if w else "")
        if w:
            self.prog_label.setText("Próg pewności:")
            self.prog.setRange(0.01, 1.0)
            self.prog.setSingleStep(0.05)
            self.prog.setValue(0.5 if "OBB" in self.metoda.currentText() else 0.25)  # OBB: przy 0,25 wiele fałszywych alarmów
            self.prog.setSuffix("")
        else:
            self.prog_label.setText("Nadwyżka nad tłem:")
            self.prog.setRange(0.5, 50.0)
            self.prog.setSingleStep(0.5)
            self.prog.setValue(4.0)
            self.prog.setSuffix(" °C")

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder z kadrami", self.folder.text() or str(REPO))
        if d:
            self.folder.setText(d)

    def pick_file(self, edit):
        f, _ = QFileDialog.getOpenFileName(self, "Wagi YOLO", edit.text() or str(REPO), "Wagi (*.pt)")
        if f:
            edit.setText(f)

    def blad(self, msg):
        QMessageBox.critical(self, "Błąd", msg)

    def analizuj(self):
        folder = Path(self.folder.text())
        if not folder.is_dir():
            return self.blad("Wskaż istniejący folder z kadrami.")
        images = find_images(folder)
        if not images:
            return self.blad(f"Brak plików *_R.JPG / *_T.JPG w {folder}.")
        yolo = METODY[self.metoda.currentIndex()][1] is not None
        for ok, p, nazwa in ((yolo, self.wagi.text(), "modelu"), (self.panele_cb.isChecked(), self.panele.text(), "detektora paneli")):
            if ok and not Path(p).is_file():
                return self.blad(f"Nie znaleziono wag {nazwa}: {p}")
        self.folder_ścieżka, self.results, self.n_done = folder, [], 0
        self.lista.clear()
        self.tabela.setRowCount(0)
        self.preview.setText("Analiza…")
        self.pix = None
        self.crop.setPixmap(QPixmap())
        self.crop.setText("Wycinek RGB")
        self.bar.setRange(0, len(images))
        self.bar.setValue(0)
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        self.save.setEnabled(False)
        self.t0 = time.time()
        self.worker = Worker(images, model=self.wagi.text() if yolo else None, paleta=self.metoda.currentIndex() == 0,
                             panele=self.panele.text() if self.panele_cb.isChecked() else None, prog=self.prog.value(),
                             rgb=self.rgb_cb.isChecked())
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.postep)
        self.worker.frame.connect(self.nowy_kadr)
        self.worker.done.connect(self.koniec)
        self.worker.failed.connect(self.porazka)
        self.thread.start()

    def przerwij(self):
        if self.worker:
            self.worker.stop = True
            self.stop.setEnabled(False)

    def postep(self, n, total):
        self.bar.setValue(n)
        self.n_done = n
        self.status()

    def nowy_kadr(self, path, r):
        r["name"] = str(path.relative_to(self.folder_ścieżka))
        self.results.append(r)
        self.lista.addItem(QListWidgetItem(f"{r['name']}  ({len(r['spots'])})"))

    def status(self, extra=""):
        spots = sum(len(r["spots"]) for r in self.results)
        self.statusBar().showMessage(f"kadrów: {self.n_done} · z wykryciami: {len(self.results)} · defektów: {spots} · "
                                     f"czas: {time.time() - self.t0:.1f} s{extra}")

    def sprzatnij(self):
        self.thread.quit()
        self.thread.wait()
        self.method = getattr(self.worker, "method", "")
        self.start.setEnabled(True)
        self.stop.setEnabled(False)

    def koniec(self, n):
        self.n_done = n
        self.sprzatnij()
        self.save.setEnabled(n > 0)
        self.status(" (przerwano)" if n < self.bar.maximum() else "")
        if not self.results:
            self.preview.setText("Brak wykryć")

    def porazka(self, msg):
        self.sprzatnij()
        self.status(" (błąd)")
        self.blad(msg)

    def pokaz(self, i):
        if not 0 <= i < len(self.results):  # lista.clear() przy nowej analizie wywołuje to z nieaktualnym indeksem
            return
        r = self.results[i]
        img = cv2.cvtColor(report.render(r["temp"], r["spots"], r["panels"]), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        self.pix = QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        self.skaluj()
        self.tabela.setRowCount(len(r["spots"]))
        for n, s in enumerate(r["spots"]):
            for c, v in enumerate((n + 1, s["type"], f"{s['score']:.2f}" if "score" in s else "—", s.get("panel") or "—", f"{s['temp_c']:.1f}", f"+{s['delta_c']:.1f}", str(s["bbox"]))):
                self.tabela.setItem(n, c, QTableWidgetItem(str(v)))
        self.tabela.resizeColumnsToContents()
        self.pokaz_wycinek(-1)

    def pokaz_wycinek(self, row):
        """Wycinek RGB defektu z zaznaczonego wiersza tabeli (self.results przechowuje pełne słowniki z rgb_crop)."""
        i = self.lista.currentRow()
        if not 0 <= i < len(self.results):
            return
        spots = self.results[i]["spots"]
        if not 0 <= row < len(spots):
            self.crop.setPixmap(QPixmap())
            self.crop.setText("Wybierz defekt z tabeli")
            return
        img = fusion.draw_crop(spots[row])
        if img is None:
            self.crop.setPixmap(QPixmap())
            self.crop.setText("brak zdjęcia RGB dla tego kadra")
            return
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        pix = QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        self.crop.setPixmap(pix.scaledToWidth(300, Qt.SmoothTransformation))

    def skaluj(self):
        if self.pix:
            self.preview.setPixmap(self.pix.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.skaluj()

    def zapisz(self):
        f, _ = QFileDialog.getSaveFileName(self, "Zapisz raport", "raport.html", "HTML (*.html)")
        if not f:
            return
        frames = [{"name": r["name"], "thumb": report.thumbnail(r["temp"], r["spots"], r["panels"]), "spots": r["spots"],
                   "registration": r.get("registration")} for r in self.results]
        try:
            report.write(Path(f), frames, self.n_done, self.method)
        except OSError as e:
            return self.blad(str(e))
        self.statusBar().showMessage(f"Zapisano: {f}")

    def closeEvent(self, e):
        if self.thread and self.thread.isRunning():
            self.worker.stop = True
            self.thread.quit()
            self.thread.wait()
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    w = Window()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
