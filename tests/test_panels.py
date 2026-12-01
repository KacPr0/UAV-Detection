from pvdet.panels import assign


def test_assign_uses_spot_center():
    panels = [(0, 0, 49, 29), (50, 0, 99, 29)]
    spots = assign([{"bbox": (60, 10, 64, 14)}, {"bbox": (45, 5, 47, 7)}, {"bbox": (10, 40, 12, 42)}], panels)
    assert [s["panel"] for s in spots] == [2, 1, None]


def test_order_keeps_tilted_row_together():
    from pvdet.panels import order
    tilted = [(x, 100 - x // 5, x + 40, 160 - x // 5) for x in range(0, 400, 45)]  # rząd opada o ~80 px
    below = [(x, 300, x + 40, 360) for x in range(0, 400, 45)]
    assert order(below + tilted[::-1]) == tilted + below
