from pvdet.pipeline import find_images


def test_find_images_t_i_r(tmp_path):
    (tmp_path / "sub").mkdir()
    for n in ("a_T.JPG", "sub/b_R.JPG", "e_T.jpg", "d_W.JPG", "x.txt"):
        (tmp_path / n).touch()
    found = find_images(tmp_path)
    assert [p.name for p in found] == ["a_T.JPG", "e_T.jpg", "b_R.JPG"]  # sortowanie po pełnej ścieżce
    assert found == sorted(found) and len(set(found)) == len(found)
