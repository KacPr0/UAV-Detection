import numpy as np

from pvdet import report


def test_render_rozmiar_i_ramka():
    temp = np.full((60, 80), 20.0, np.float32)
    temp[30:34, 40:44] = 40.0
    spots = [{"type": "hotspot", "bbox": (40, 30, 43, 33), "temp_c": 40.0, "delta_c": 20.0}]
    bez = report.render(temp, [])
    z = report.render(temp, spots)
    assert z.dtype == np.uint8 and z.shape == (60, 80, 3)
    assert (z != bez).any()
    assert tuple(z[27, 40]) == report.COLORS["hotspot"]  # górny bok ramki (y1 - 3)


def test_render_poly_i_nieznany_typ():
    temp = np.full((60, 80), 20.0, np.float32)
    temp[:, :40] = 25.0
    poly = [[10, 10], [50, 14], [48, 40], [8, 36]]
    s = {"type": "NieznanyTyp", "poly": poly, "bbox": (8, 10, 50, 40), "temp_c": 30.0, "delta_c": 10.0}
    z = report.render(temp, [s])
    assert (z != report.render(temp, [])).any()
    assert tuple(z[10, 10]) == report.DEFAULT_COLOR


def test_write_kolumna_rgb_i_rejestracja(tmp_path):
    temp = np.full((60, 80), 20.0, np.float32)
    temp[:, :40] = 25.0
    s = {"type": "Bypass", "bbox": (10, 10, 30, 30), "temp_c": 30.0, "delta_c": 10.0,
         "rgb_poly": [[10, 10], [30, 10], [30, 30], [10, 30]], "rgb_hot": (20.0, 20.0),
         "rgb_crop": np.full((40, 40, 3), 90, np.uint8), "rgb_crop_origin": (0, 0)}
    frame = {"name": "a_T.JPG", "thumb": report.thumbnail(temp, [s]), "spots": [s],
             "registration": {"d": (4.0, 37.0), "ncc": 0.41, "ok": False}}
    out = tmp_path / "r.html"
    report.write(out, [frame], 1, "m")
    h = out.read_text(encoding="utf-8")
    assert "<th>RGB</th>" in h and "Bypass: 1" in h
    assert "rejestracja RGB: d = (4, 37) px, NCC 0,41 (niepewna)" in h
    del s["rgb_crop"], frame["registration"]
    report.write(out, [frame], 1, "m")
    assert "<th>RGB</th>" not in out.read_text(encoding="utf-8")
