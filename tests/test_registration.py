import cv2
import numpy as np

from pvdet import registration as R


def test_register_recovers_known_shift():
    rng = np.random.default_rng(0)
    rgb = cv2.GaussianBlur(rng.random((1520, 2028)).astype(np.float32), (0, 0), 6)
    rgb = cv2.cvtColor((rgb / rgb.max() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    thermal = cv2.cvtColor(R.warp_rgb(rgb, (512, 640), d=(4, 37)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    assert R.register(thermal, rgb)["d"] == (4.0, 37.0)
    assert R.register(thermal, rgb, prior=(0, 30))["d"] == (4.0, 37.0)


def test_box_maps_inside_rgb():
    x1, y1, x2, y2 = R.thermal_box_to_rgb((300, 240, 340, 270), {"d": (0, 0)}, (512, 640), (1520, 2028))
    assert 0 < x1 < x2 < 2028 and 0 < y1 < y2 < 1520 and abs((x2 - x1) / 40 - 1.31) < 0.05
