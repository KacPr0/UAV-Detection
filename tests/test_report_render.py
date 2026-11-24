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
