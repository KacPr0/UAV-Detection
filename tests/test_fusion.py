import cv2
import numpy as np

from pvdet import fusion
from pvdet import registration as R


def test_fuse_maps_hot_spot_onto_rgb_mark(tmp_path):
    rng = np.random.default_rng(0)
    rgb = cv2.GaussianBlur(rng.random((1520, 2028)).astype(np.float32), (0, 0), 6)
    rgb = cv2.cvtColor((rgb / rgb.max() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    # znacznik na RGB w miejscu, które po rejestracji ma trafić w piksel termo (320, 250)
    m = R.affine(rgb.shape[1], (512, 640), (4, 37), rgb.shape[:2])
    mark = (m @ [320, 250, 1]).round().astype(int)
    cv2.circle(rgb, tuple(mark), 3, (0, 0, 255), -1)
    temp = cv2.cvtColor(R.warp_rgb(rgb, (512, 640), d=(4, 37)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    temp[250, 320] = 500.0  # najgorętszy punkt

    (tmp_path / "DJI_0001_W.JPG").touch()
    defects = [{"poly": [[300, 235], [345, 235], [345, 265], [300, 265]]}]
    reg = fusion.fuse(tmp_path / "DJI_0001_T.JPG", temp, defects, rgb=rgb)

    assert reg["d"] == (4.0, 37.0) and reg["ok"]
    assert np.hypot(*(np.array(defects[0]["rgb_hot"]) - mark)) < 2
    assert defects[0]["rgb_crop"].shape[0] > 0 and fusion.draw_crop(defects[0]) is not None


def test_no_rgb_pair_returns_none(tmp_path):
    assert fusion.fuse(tmp_path / "DJI_0001_T.JPG", np.zeros((512, 640), np.float32), []) is None


def test_find_rgb_tolerates_one_second_offset(tmp_path):
    for n in ("DJI_20260412101030_0359_W.JPG", "DJI_20260412101034_0360_W.JPG"):
        (tmp_path / n).touch()
    assert fusion.find_rgb(tmp_path / "DJI_20260412101031_0359_T.JPG").name == "DJI_20260412101030_0359_W.JPG"
    assert fusion.find_rgb(tmp_path / "DJI_20260412101031_0361_T.JPG") is None
