"""Pure WD14 ONNX tagging helpers. No Gradio/webui imports — unit-testable."""
from __future__ import annotations

import csv
from functools import lru_cache
import numpy as np
from PIL import Image

MODEL_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"
GENERAL_CAT = 0
CHARACTER_CAT = 4
RATING_CAT = 9


def load_labels(csv_path):
    names, cats = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names.append(row["name"])
            cats.append(int(row["category"]))
    return names, cats


def filter_tags(probs, names, cats, threshold, include_char):
    out = []
    for i, name in enumerate(names):
        cat = cats[i]
        if cat == RATING_CAT:
            continue
        if cat == CHARACTER_CAT and not include_char:
            continue
        if cat not in (GENERAL_CAT, CHARACTER_CAT):
            continue
        score = float(probs[i])
        if score >= threshold:
            out.append((name, score))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def _is_emoticon(tag):
    return len(tag) <= 3 and not any(c.isalnum() for c in tag.replace("_", ""))


def format_tags(pairs):
    formatted = []
    for name, _ in pairs:
        tag = name if _is_emoticon(name) else name.replace("_", " ")
        tag = tag.replace("(", r"\(").replace(")", r"\)")
        formatted.append(tag)
    return ", ".join(formatted)


def build_prompt(current, tags):
    current = current or ""
    if not tags:
        return current
    if current.strip():
        return current.rstrip().rstrip(",") + ", " + tags
    return tags


def preprocess(pil, size):
    """PIL -> ndarray (1,size,size,3) float32 BGR 0-255, white square pad."""
    import cv2
    rgba = pil.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    arr = np.asarray(canvas.convert("RGB"), dtype=np.uint8)  # HWC RGB
    h, wd = arr.shape[:2]
    side = max(h, wd)
    pad = np.full((side, side, 3), 255, dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - wd) // 2
    pad[y0:y0 + h, x0:x0 + wd] = arr
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    resized = cv2.resize(pad, (size, size), interpolation=interp)
    bgr = resized[:, :, ::-1].astype(np.float32)  # RGB -> BGR, keep 0-255
    return np.expand_dims(bgr, 0)


class Tagger:
    def __init__(self):
        self._session = None
        self._names = None
        self._cats = None
        self._size = 448
        self._input_name = None
        self._output_name = None

    def _ensure_loaded(self):
        if self._session is not None:
            return
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        model_path = hf_hub_download(MODEL_REPO, "model.onnx")
        csv_path = hf_hub_download(MODEL_REPO, "selected_tags.csv")
        self._names, self._cats = load_labels(csv_path)
        self._session = ort.InferenceSession(
            model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        inp = self._session.get_inputs()[0]
        dim = inp.shape[1] if len(inp.shape) >= 2 else None
        self._size = dim if isinstance(dim, int) else 448
        self._input_name = inp.name
        self._output_name = self._session.get_outputs()[0].name

    def tag(self, pil, threshold=0.35, include_char=True):
        self._ensure_loaded()
        x = preprocess(pil, self._size)
        probs = self._session.run([self._output_name], {self._input_name: x})[0][0]
        probs = np.asarray(probs, dtype=np.float32)
        if float(probs.min()) < 0.0 or float(probs.max()) > 1.0:
            probs = 1.0 / (1.0 + np.exp(-probs))  # logits -> sigmoid (defensive)
        return filter_tags(probs, self._names, self._cats, threshold, include_char)


@lru_cache(maxsize=1)
def get_tagger():
    return Tagger()
