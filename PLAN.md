# WD14 img2img Inline Tagger — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a toprow button in Forge img2img that tags the loaded init image with WD14 (ONNX, GPU) and appends the tags to the img2img prompt.

**Architecture:** Standalone extension. Pure-ONNX inference module (`wd14_onnx.py`, no webui imports, unit-tested) + webui integration script (`wd14_img2img.py`, captures img2img prompt/image components and wires a Gradio button) + a JS file that mirrors a button into the toprow next to `#img2img_style_apply` and triggers the real Gradio button.

**Tech Stack:** Python 3.13, onnxruntime 1.27 (CUDA), huggingface_hub, numpy, opencv, Pillow, Gradio (Forge), A1111/Forge script & JS callback system.

## Global Constraints

- Target install: `C:\Users\user\Desktop\Programlar\sd-webui-forge-classic-neo\sd-webui-forge-classic-neo`
- Extension dir (`EXT`): `…\extensions\sd-forge-wd14-img2img`
- Venv python (`VENV_PY`): `…\sd-webui-forge-classic-neo\venv\Scripts\python.exe`
- Model: `SmilingWolf/wd-eva02-large-tagger-v3` (constant `MODEL_REPO`). Input 448px (read from model, fallback 448).
- Tag categories: general=0, character=4, rating=9. Include general always; character only if flag; never rating.
- Format: underscore→space (keep underscores in pure-emoticon tags), escape `(`→`\(`, `)`→`\)`.
- Prompt write mode: **append** (`, ` separator; no leading comma when prompt empty).
- Defaults: threshold 0.35, include_char True.
- No new pip installs (deps already in venv; `--skip-prepare-environment` is active so `install.py` would not run anyway).
- Tests run with `VENV_PY` directly (no pytest dependency); each test file is a runnable script that prints PASS lines and a summary.
- All commits go to a git repo initialized inside `EXT` (Forge root is not a git repo).

Shorthand used in commands below (run from `EXT` unless noted):
- `VENV_PY` = `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe"`

---

### Task 0: Scaffold + git init + dependency sanity

**Files:**
- Create: `EXT/.gitignore`
- Create: `EXT/scripts/` , `EXT/tests/` , `EXT/javascript/` (javascript+scripts already exist)

**Interfaces:**
- Produces: an initialized git repo in `EXT`; confirmation that onnxruntime/hf_hub/cv2 import in the venv.

- [ ] **Step 1: Create `.gitignore`**

```
__pycache__/
*.pyc
```

- [ ] **Step 2: Init repo and verify deps import**

Run (from `EXT`):
```bash
git init -q && mkdir -p scripts tests javascript
"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" -c "import onnxruntime, huggingface_hub, cv2, numpy, PIL; print('deps OK', onnxruntime.get_available_providers())"
```
Expected: `deps OK [... 'CUDAExecutionProvider', 'CPUExecutionProvider']`

- [ ] **Step 3: Commit**

```bash
git add .gitignore && git commit -q -m "chore: scaffold wd14 img2img extension"
```

---

### Task 1: Pure tag logic — `filter_tags`, `format_tags`, `build_prompt`

**Files:**
- Create: `EXT/scripts/wd14_onnx.py`
- Test: `EXT/tests/test_wd14_onnx.py`

**Interfaces:**
- Produces:
  - `MODEL_REPO: str`, `GENERAL_CAT=0`, `CHARACTER_CAT=4`, `RATING_CAT=9`
  - `load_labels(csv_path) -> (names: list[str], cats: list[int])`
  - `filter_tags(probs, names, cats, threshold: float, include_char: bool) -> list[tuple[str,float]]`
  - `format_tags(pairs: list[tuple[str,float]]) -> str`
  - `build_prompt(current: str, tags: str) -> str`

- [ ] **Step 1: Write the failing test**

Create `EXT/tests/test_wd14_onnx.py`:
```python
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


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_wd14_onnx.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'wd14_onnx'`

- [ ] **Step 3: Write minimal implementation**

Create `EXT/scripts/wd14_onnx.py`:
```python
"""Pure WD14 ONNX tagging helpers. No Gradio/webui imports — unit-testable."""
from __future__ import annotations

import csv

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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_wd14_onnx.py`
Expected: `All 5 tests passed.`

- [ ] **Step 5: Commit**

```bash
git add scripts/wd14_onnx.py tests/test_wd14_onnx.py
git commit -q -m "feat: WD14 tag filter/format/append pure logic + tests"
```

---

### Task 2: Image preprocessing — `preprocess`

**Files:**
- Modify: `EXT/scripts/wd14_onnx.py` (add `preprocess`)
- Test: `EXT/tests/test_wd14_onnx.py` (add a preprocess test)

**Interfaces:**
- Consumes: nothing new.
- Produces: `preprocess(pil: PIL.Image, size: int) -> np.ndarray` shape `(1, size, size, 3)`, dtype float32, BGR, range 0–255, white square-pad.

- [ ] **Step 1: Write the failing test** — append to `EXT/tests/test_wd14_onnx.py` before the `__main__` block:

```python
def test_preprocess_shape_dtype_range():
    img = Image.new("RGB", (100, 60), (10, 20, 30))
    x = w.preprocess(img, 448)
    assert x.shape == (1, 448, 448, 3)
    assert x.dtype == np.float32
    assert 0.0 <= float(x.min()) and float(x.max()) <= 255.0


def test_preprocess_pads_with_white():
    # tall 2x10 image -> horizontal white padding present at the corners
    img = Image.new("RGB", (2, 10), (0, 0, 0))
    x = w.preprocess(img, 32)
    assert float(x[0, 0, 0].max()) == 255.0  # top-left corner is padding -> white
```

- [ ] **Step 2: Run test to verify it fails**

Run: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_wd14_onnx.py`
Expected: FAIL — `AttributeError: module 'wd14_onnx' has no attribute 'preprocess'`

- [ ] **Step 3: Write minimal implementation** — add to `EXT/scripts/wd14_onnx.py` (top: add `import numpy as np`; body: add function):

```python
import numpy as np  # add near top with other imports


def preprocess(pil, size):
    """PIL -> ndarray (1,size,size,3) float32 BGR 0-255, white square pad."""
    import cv2
    rgba = pil.convert("RGBA")
    canvas = __import__("PIL.Image", fromlist=["Image"]).new("RGBA", rgba.size, (255, 255, 255, 255))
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
```

Note: keep the existing `from PIL import` out of module top to avoid a hard import at webui load if Pillow path differs; the `__import__` form above resolves `PIL.Image.new` locally. If preferred, replace with a top-level `from PIL import Image` and `Image.new(...)` — both acceptable; pick one and keep it consistent.

- [ ] **Step 4: Run test to verify it passes**

Run: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_wd14_onnx.py`
Expected: `All 7 tests passed.`

- [ ] **Step 5: Commit**

```bash
git add scripts/wd14_onnx.py tests/test_wd14_onnx.py
git commit -q -m "feat: WD14 image preprocess (square pad, BGR, 448) + tests"
```

---

### Task 3: Model load + `Tagger.tag()` end-to-end (ONNX, GPU)

**Files:**
- Modify: `EXT/scripts/wd14_onnx.py` (add `Tagger`, `get_tagger`)
- Test: `EXT/tests/test_integration_smoke.py` (downloads model — opt-in, run once)

**Interfaces:**
- Consumes: `load_labels`, `preprocess`, `filter_tags`.
- Produces:
  - `class Tagger` with `tag(pil, threshold=0.35, include_char=True) -> list[tuple[str,float]]` and attribute `_session` (onnxruntime InferenceSession after first `tag`).
  - `get_tagger() -> Tagger` (cached singleton).

- [ ] **Step 1: Write the smoke test**

Create `EXT/tests/test_integration_smoke.py`:
```python
"""Smoke test. FIRST RUN downloads ~1.2GB model to the HuggingFace cache."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from PIL import Image
import wd14_onnx as w

tagger = w.get_tagger()
pairs = tagger.tag(Image.new("RGB", (448, 448), (128, 128, 128)), 0.35, True)
print("providers:", tagger._session.get_providers())
print("tags returned:", len(pairs))
assert isinstance(pairs, list)
for name, score in pairs:
    assert 0.0 <= score <= 1.0, (name, score)
# A flat gray image must not surface rating tags (filtered) and must not crash.
print("SMOKE OK")
```

- [ ] **Step 2: Run to verify it fails**

Run: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_integration_smoke.py`
Expected: FAIL — `AttributeError: module 'wd14_onnx' has no attribute 'get_tagger'`

- [ ] **Step 3: Write minimal implementation** — add to `EXT/scripts/wd14_onnx.py` (top: `from functools import lru_cache`):

```python
from functools import lru_cache  # add near top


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
```

- [ ] **Step 4: Run to verify it passes**

Run: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_integration_smoke.py`
Expected (first run downloads model, then): prints `providers: [...]` (ideally includes `CUDAExecutionProvider`), `tags returned: <n>`, `SMOKE OK`.

- [ ] **Step 5: Re-run the pure unit tests (no regression)**

Run: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_wd14_onnx.py`
Expected: `All 7 tests passed.`

- [ ] **Step 6: Commit**

```bash
git add scripts/wd14_onnx.py tests/test_integration_smoke.py
git commit -q -m "feat: WD14 ONNX Tagger model load + tag() + smoke test"
```

---

### Task 4: webui integration — component capture, UI accordion, click wiring

**Files:**
- Create: `EXT/scripts/wd14_img2img.py`

**Interfaces:**
- Consumes: `wd14_onnx.get_tagger`, `wd14_onnx.format_tags`, `wd14_onnx.build_prompt`.
- Produces: a Gradio `gr.Button(elem_id="wd14_i2i_run")` in the img2img scripts area, wired to append tags to `#img2img_prompt`. Captures `img2img_prompt` and the init-image `logical_image_background` component.

This task is verified by **manual integration** (Gradio/webui can't be unit-tested headlessly here). Steps include the exact code and the exact observation to confirm.

- [ ] **Step 1: Write the integration script**

Create `EXT/scripts/wd14_img2img.py`:
```python
"""img2img inline WD14 tagger: toprow button -> tag init image -> append to prompt."""
import sys
from pathlib import Path

import gradio as gr
from modules import scripts, script_callbacks

sys.path.insert(0, str(Path(__file__).resolve().parent))  # import sibling wd14_onnx
import wd14_onnx  # noqa: E402

_state = {"pending_canvas": False, "prompt": None, "image": None}


def _on_after_component(component, **kwargs):
    eid = kwargs.get("elem_id")
    if eid == "img2img_prompt":
        _state["prompt"] = component
        return
    if eid == "img2img_image":            # ForgeCanvas HTML block (fires first)
        _state["pending_canvas"] = True
        return
    classes = getattr(component, "elem_classes", None) or []
    if _state["pending_canvas"] and "logical_image_background" in classes:
        _state["image"] = component       # = init_img.background, outputs PIL
        _state["pending_canvas"] = False


script_callbacks.on_after_component(_on_after_component)


def _run_tagging(image, threshold, include_char, current_prompt):
    if image is None:
        return gr.update(), "WD14: no image loaded"
    try:
        pairs = wd14_onnx.get_tagger().tag(image, float(threshold), bool(include_char))
        tags = wd14_onnx.format_tags(pairs)
        new_prompt = wd14_onnx.build_prompt(current_prompt or "", tags)
        return gr.update(value=new_prompt), f"WD14: added {len(pairs)} tags"
    except Exception as e:  # noqa: BLE001
        print(f"[WD14 img2img] error: {e}")
        return gr.update(), f"WD14 error: {e}"


class WD14Script(scripts.Script):
    def title(self):
        return "WD14 img2img Tagger"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if is_img2img else False

    def ui(self, is_img2img):
        if not is_img2img:
            return []
        with gr.Accordion("\U0001f3f7️ WD14 Tagger", open=False):
            run_btn = gr.Button("Tag → Prompt", elem_id="wd14_i2i_run", variant="secondary")
            threshold = gr.Slider(0.0, 1.0, value=0.35, step=0.01, label="Threshold")
            include_char = gr.Checkbox(value=True, label="Include character tags")
            status = gr.HTML("")
        if _state["prompt"] is not None and _state["image"] is not None:
            run_btn.click(
                fn=_run_tagging,
                inputs=[_state["image"], threshold, include_char, _state["prompt"]],
                outputs=[_state["prompt"], status],
            )
        else:
            print("[WD14 img2img] WARN: prompt/image components not captured")
        return [run_btn, threshold, include_char, status]
```

- [ ] **Step 2: Restart Forge and confirm load (no errors)**

Restart the webui. In the console, confirm there is **no** `Error loading script: wd14_img2img.py` and **no** `WD14 img2img] WARN: prompt/image components not captured`.
Expected: extension loads silently; img2img tab shows a `🏷️ WD14 Tagger` accordion (collapsed) in the scripts area.

- [ ] **Step 3: Manual function check via the accordion button**

In img2img: load an image into the init-image canvas, open the `🏷️ WD14 Tagger` accordion, click **Tag → Prompt**.
Expected: prompt textbox gains appended tags; status shows `WD14: added N tags`. Toggling **Include character tags** off and re-clicking yields fewer/no character tags; raising **Threshold** yields fewer tags. Clicking with an empty canvas shows `WD14: no image loaded` and does not change the prompt.

- [ ] **Step 4: Commit**

```bash
git add scripts/wd14_img2img.py
git commit -q -m "feat: img2img WD14 integration (capture, accordion UI, click wiring)"
```

---

### Task 5: Toprow button injection — `wd14_button.js`

**Files:**
- Create: `EXT/javascript/wd14_button.js`

**Interfaces:**
- Consumes: the DOM id `#wd14_i2i_run` (from Task 4) and `#img2img_style_apply` (Forge toprow).
- Produces: a `#wd14_i2i_toprow_btn` button placed right after the styles-apply button; clicking it triggers `#wd14_i2i_run`.

Verified by **manual integration**.

- [ ] **Step 1: Write the JS**

Create `EXT/javascript/wd14_button.js`:
```javascript
(function () {
  function insertWd14Button() {
    const app = gradioApp();
    if (!app) return;
    const anchor = app.querySelector("#img2img_style_apply");
    if (!anchor) return;
    if (app.querySelector("#wd14_i2i_toprow_btn")) return;  // idempotent
    const btn = document.createElement("button");
    btn.id = "wd14_i2i_toprow_btn";
    btn.className = anchor.className;          // match ToolButton styling
    btn.textContent = "🏷️";    // 🏷️
    btn.title = "WD14: tag the loaded img2img image into the prompt";
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      const real = gradioApp().querySelector("#wd14_i2i_run");
      if (real) real.click();
    });
    anchor.parentNode.insertBefore(btn, anchor.nextSibling);
  }
  if (typeof onUiLoaded === "function") onUiLoaded(insertWd14Button);
  if (typeof onUiUpdate === "function") onUiUpdate(insertWd14Button);
})();
```

- [ ] **Step 2: Hard-refresh and verify placement**

Restart Forge (JS is loaded at startup), then hard-refresh the browser (Ctrl+F5). Go to img2img.
Expected: a `🏷️` button sits immediately to the right of the styles-apply (📋) button in the img2img toprow.

- [ ] **Step 3: Verify the toprow button works end-to-end**

Load an image into img2img init canvas → click the toprow `🏷️` button (NOT the accordion one).
Expected: identical behavior to Task 4 Step 3 — tags appended to prompt, status updates in the accordion. Switch tabs away and back; the button persists (idempotent re-insert).

- [ ] **Step 4: Commit**

```bash
git add javascript/wd14_button.js
git commit -q -m "feat: inject WD14 button into img2img toprow next to styles-apply"
```

---

### Task 6: README + acceptance checklist + final commit

**Files:**
- Create: `EXT/README.md`

**Interfaces:**
- Consumes: everything above. Produces: user-facing docs + a final verified state.

- [ ] **Step 1: Write README**

Create `EXT/README.md`:
```markdown
# WD14 img2img Inline Tagger (Forge Classic Neo)

Adds a 🏷️ button to the img2img toprow (next to "Apply styles"). Click it to tag the
loaded init image with WD14 (`SmilingWolf/wd-eva02-large-tagger-v3`, ONNX/GPU) and
append the tags to the img2img prompt.

## Settings (img2img → "🏷️ WD14 Tagger" accordion)
- Threshold (default 0.35), Include character tags (default on).

## Requirements
Already present in the Forge Neo venv: onnxruntime (CUDA), huggingface_hub, opencv,
numpy, Pillow. First click downloads ~1.2GB model to the HuggingFace cache.

## Notes
- Tags: general + character (rating excluded). Format: spaces, escaped parens.
- Write mode: append to existing prompt.
- Independent of the wd14-tagger tab extension.

## Tests
- `venv/Scripts/python.exe tests/test_wd14_onnx.py` — pure logic (fast, no model).
- `venv/Scripts/python.exe tests/test_integration_smoke.py` — downloads model, smoke run.
```

- [ ] **Step 2: Full acceptance pass**

Run both test files; both must pass:
```bash
"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_wd14_onnx.py
"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe" tests/test_integration_smoke.py
```
Then in Forge img2img, with a real anime image loaded: click the toprow 🏷️ → confirm sensible tags (e.g. `1girl`, `long hair`) appended, no rating tags, parens escaped.
Expected: `All 7 tests passed.`, `SMOKE OK`, and correct in-UI behavior.

- [ ] **Step 3: Commit**

```bash
git add README.md && git commit -q -m "docs: README + acceptance checklist"
```

---

## Self-Review

**Spec coverage:** model EVA02-large-v3 (Task 3 `MODEL_REPO`) ✓; append mode (Task 1 `build_prompt`) ✓; format underscore/paren/emoticon (Task 1 `format_tags`) ✓; threshold slider 0.35 (Task 4 UI) ✓; general+character, rating excluded (Task 1 `filter_tags`) ✓; CUDA provider + CPU fallback (Task 3) ✓; toprow button next to `#img2img_style_apply` (Task 5) ✓; ForgeCanvas capture via `logical_image_background` (Task 4) ✓; settings in accordion, button in toprow (Tasks 4+5) ✓; out-of-scope items not implemented ✓.

**Placeholder scan:** no TBD/TODO; all code blocks complete; tests have real assertions.

**Type consistency:** `filter_tags` returns `list[(name,score)]` consumed by `format_tags`; `Tagger.tag` returns same shape; `build_prompt(current, tags)` string→string; `get_tagger()` used in Task 4 matches Task 3 definition; elem_ids `wd14_i2i_run` (Task 4) and `img2img_style_apply` (Forge) referenced consistently in Task 5.
