import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import numpy as np
from PIL import Image
import wd14_onnx as w


def test_filter_excludes_rating_and_sorts():
    names = ["1girl", "solo", "explicit", "charname"]
    cats = [0, 0, 9, 4]
    probs = np.array([0.9, 0.4, 0.99, 0.8])
    res = w.filter_tags(probs, names, cats, 0.35, include_char=True)
    assert [n for n, _ in res] == ["1girl", "charname", "solo"]


def test_filter_excludes_char_when_flag_off():
    names = ["1girl", "charname"]
    cats = [0, 4]
    probs = np.array([0.9, 0.95])
    res = w.filter_tags(probs, names, cats, 0.35, include_char=False)
    assert [n for n, _ in res] == ["1girl"]


def test_filter_threshold():
    names = ["a", "b"]
    cats = [0, 0]
    probs = np.array([0.5, 0.2])
    res = w.filter_tags(probs, names, cats, 0.35, include_char=True)
    assert [n for n, _ in res] == ["a"]


def test_format_underscore_and_paren_escape():
    pairs = [("long_hair", 0.9), ("kenshin_(character)", 0.8), ("^_^", 0.7)]
    out = w.format_tags(pairs)
    assert out == r"long hair, kenshin \(character\), ^_^"


def test_build_prompt_append():
    assert w.build_prompt("masterpiece", "1girl, solo") == "masterpiece, 1girl, solo"
    assert w.build_prompt("", "1girl") == "1girl"
    assert w.build_prompt("a,", "b") == "a, b"
    assert w.build_prompt("x", "") == "x"


def test_preprocess_shape_dtype_range():
    img = Image.new("RGB", (100, 60), (10, 20, 30))
    x = w.preprocess(img, 448)
    assert x.shape == (1, 448, 448, 3)
    assert x.dtype == np.float32
    assert 0.0 <= float(x.min()) and float(x.max()) <= 255.0


def test_preprocess_pads_with_white():
    # tall 2x10 image -> horizontal white padding at the corners
    img = Image.new("RGB", (2, 10), (0, 0, 0))
    x = w.preprocess(img, 32)
    assert float(x[0, 0, 0].max()) == 255.0  # top-left corner is padding -> white


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
