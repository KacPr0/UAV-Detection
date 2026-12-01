import numpy as np

from pvdet.yolo import detect_obb


class _T:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class _Obb:
    def __init__(self, polys, conf, cls):
        self.xyxyxyxy, self.conf, self.cls = _T(polys), _T(conf), _T(cls)

    def __len__(self):
        return len(self.conf)


class _Model:
    names = {0: "SingleHotSpot", 2: "Bypass"}

    def __init__(self, obb):
        self.obb = obb

    def predict(self, image, conf, verbose):
        return [type("R", (), {"obb": self.obb})()]


def test_detect_obb_pola():
    temp = np.full((100, 120), 20.0, np.float32)
    temp[30:35, 40:45] = 50.0
    temp[90, 5] = 99.0  # poza wielokątem
    poly = [[30, 20], [70, 20], [70, 50], [30, 50]]
    m = _Model(_Obb([poly], [0.8], [2]))
    (d,) = detect_obb(m, temp, np.zeros((100, 120, 3), np.uint8))
    assert d["type"] == "Bypass" and d["poly"] == [[float(x), float(y)] for x, y in poly]
    assert d["bbox"] == (30, 20, 70, 50) and abs(d["score"] - 0.8) < 1e-6
    assert d["temp_c"] == 50.0 and d["delta_c"] == 30.0


def test_detect_obb_przycina_do_kadru_i_pusty_wynik():
    temp = np.full((50, 60), 20.0, np.float32)
    temp[49, 59] = 40.0
    m = _Model(_Obb([[[40, 30], [90, 30], [90, 80], [40, 80]]], [0.5], [0]))
    (d,) = detect_obb(m, temp, None)
    assert d["bbox"] == (40, 30, 59, 49) and d["temp_c"] == 40.0
    assert detect_obb(_Model(_Obb(np.zeros((0, 4, 2)), [], [])), temp, None) == []
    assert detect_obb(_Model(None), temp, None) == []
