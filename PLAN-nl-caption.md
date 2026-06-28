# Florence-2 NL Caption Button — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second img2img toprow button that captions the loaded image with Florence-2 (natural language, for Flux-style models) and writes the caption into the prompt.

**Architecture:** New isolated `florence_caption.py` inference module (CPU-resident model, GPU-shuttle per call, CUDA→CPU fallback). Extend the existing `wd14_img2img.py` integration (reuse its single component capture; add a button + dropdown + `_run_caption`). Extend `wd14_button.js` to inject a second toprow button and add a MutationObserver so both buttons survive re-renders.

**Tech Stack:** Python 3.13, transformers 4.56.2, torch 2.11+cu130, Pillow, Gradio (Forge), A1111/Forge script & JS callbacks.

## Global Constraints

- EXT dir: `C:\Users\user\Desktop\Programlar\sd-webui-forge-classic-neo\sd-webui-forge-classic-neo\extensions\sd-forge-wd14-img2img`
- VENV_PY: `"C:/Users/user/Desktop/Programlar/sd-webui-forge-classic-neo/sd-webui-forge-classic-neo/venv/Scripts/python.exe"` (run git/tests from EXT).
- Model: `microsoft/Florence-2-large`, `transformers` with `trust_remote_code=True`.
- Tasks: exactly `("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>")`; default `<MORE_DETAILED_CAPTION>`.
- VRAM: model loaded once on CPU; per `caption()` move to GPU (fp16) → generate → move back to CPU + `torch.cuda.empty_cache()`. No CUDA → CPU (fp32). CUDA OOM → empty cache + retry once on CPU.
- Generation: `max_new_tokens=1024, num_beams=3, do_sample=False`.
- Prompt write mode: replace (overwrite), same as the WD14 button.
- Accordion label becomes `🏷️ Auto Tagger / Caption`.
- Reuse the existing `_state` capture in `wd14_img2img.py`; do NOT add a second `on_after_component`.
- Heavy imports (torch/transformers) lazy inside methods. Captioner imported defensively (None on failure).
- Commits go to the existing git repo in EXT. Tests run with `VENV_PY` (no pytest), print PASS + summary.

---

### Task 1: Florence-2 inference module `florence_caption.py`

**Files:**
- Create: `EXT/scripts/florence_caption.py`
- Test: `EXT/tests/test_florence_caption.py` (fast unit — no download)
- Test: `EXT/tests/test_florence_smoke.py` (downloads ~1.5 GB — run once)

**Interfaces:**
- Produces:
  - `MODEL_REPO = "microsoft/Florence-2-large"`
  - `VALID_TASKS = ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>")`
  - `class Captioner` with `caption(pil, task="<MORE_DETAILED_CAPTION>") -> str` (validates task BEFORE loading) and attribute `_model` (None until first valid caption).
  - `get_captioner() -> Captioner` (cached singleton).

- [ ] **Step 1: Write the fast unit test**

Create `EXT/tests/test_florence_caption.py`:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from PIL import Image
import florence_caption as fc


def test_valid_tasks_constant():
    assert fc.VALID_TASKS == ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>")


def test_invalid_task_raises_without_loading():
    cap = fc.get_captioner()
    img = Image.new("RGB", (32, 32), (0, 0, 0))
    raised = False
    try:
        cap.caption(img, "<BOGUS>")
    except ValueError:
        raised = True
    assert raised
    assert cap._model is None  # invalid task must NOT trigger a model load


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
```
Run: `<VENV_PY> tests/test_florence_caption.py` → expect FAIL: `ModuleNotFoundError: No module named 'florence_caption'`.

- [ ] **Step 2: Implement the module**

Create `EXT/scripts/florence_caption.py`:
```python
"""Florence-2 natural-language image captioning. No Gradio/webui imports — isolated."""
from __future__ import annotations

from functools import lru_cache

MODEL_REPO = "microsoft/Florence-2-large"
VALID_TASKS = ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>")


class Captioner:
    def __init__(self):
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        self._model = AutoModelForCausalLM.from_pretrained(
            MODEL_REPO, trust_remote_code=True, torch_dtype=torch.float32
        )
        self._processor = AutoProcessor.from_pretrained(
            MODEL_REPO, trust_remote_code=True
        )
        self._model.to("cpu")
        self._model.eval()

    def _run(self, pil, task, device, dtype):
        import torch
        self._model.to(device, dtype)
        inputs = self._processor(text=task, images=pil.convert("RGB"), return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        pixel_values = inputs["pixel_values"].to(device, dtype)
        with torch.no_grad():
            generated_ids = self._model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
            )
        text = self._processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self._processor.post_process_generation(
            text, task=task, image_size=(pil.width, pil.height)
        )
        return str(parsed[task]).strip()

    def caption(self, pil, task="<MORE_DETAILED_CAPTION>"):
        if task not in VALID_TASKS:
            raise ValueError(f"invalid task {task!r}; must be one of {VALID_TASKS}")
        self._ensure_loaded()
        import torch
        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        dtype = torch.float16 if use_cuda else torch.float32
        try:
            try:
                return self._run(pil, task, device, dtype)
            except RuntimeError as e:
                if use_cuda and "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    return self._run(pil, task, "cpu", torch.float32)
                raise
        finally:
            self._model.to("cpu")
            if use_cuda:
                torch.cuda.empty_cache()


@lru_cache(maxsize=1)
def get_captioner():
    return Captioner()
```

- [ ] **Step 3: Run the unit test, expect pass**

Run: `<VENV_PY> tests/test_florence_caption.py` → expect `All 2 tests passed.`

- [ ] **Step 4: Write the smoke test**

Create `EXT/tests/test_florence_smoke.py`:
```python
"""Smoke test. FIRST RUN downloads ~1.5GB Florence-2-large to the HuggingFace cache."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from PIL import Image
import florence_caption as fc
import torch

img = Image.new("RGB", (256, 256), (120, 140, 160))
text = fc.get_captioner().caption(img, "<MORE_DETAILED_CAPTION>")
print("cuda:", torch.cuda.is_available())
print("caption:", repr(text))
assert isinstance(text, str) and text.strip() != ""
assert " " in text.strip(), "expected a phrase, got a single token"
print("FLORENCE SMOKE OK")
```

- [ ] **Step 5: Run the smoke test (DOWNLOADS ~1.5 GB on first run)**

Run with a long timeout (set the tool timeout to 600000 ms): `<VENV_PY> tests/test_florence_smoke.py`
Expected: prints `cuda: True/False`, a `caption:` line with a phrase, and `FLORENCE SMOKE OK`.
- If the download fails (network) → report BLOCKED with the exact error; do not fake success.
- If `trust_remote_code`/transformers raises while loading the custom Florence-2 code → report BLOCKED with the exact traceback line (do not patch transformers).
- CPU-only resolution is acceptable (note it); the test should still pass.

- [ ] **Step 6: Commit**

```bash
git add scripts/florence_caption.py tests/test_florence_caption.py tests/test_florence_smoke.py
git commit -q -m "feat: Florence-2 natural-language captioner module + tests"
```

---

### Task 2: Wire the caption button into `wd14_img2img.py`

**Files:**
- Modify (full rewrite): `EXT/scripts/wd14_img2img.py`

**Interfaces:**
- Consumes: `florence_caption.get_captioner().caption(pil, task)`, existing `wd14_onnx` API, existing `_state`.
- Produces: a `gr.Button(elem_id="florence_i2i_run")` + a `gr.Dropdown` (caption detail) in the accordion, wired to replace the prompt with a caption.

Runtime/UI verification is deferred to the controller (cannot launch Forge here). Static gate: `py_compile`.

- [ ] **Step 1: Replace the file content**

Overwrite `EXT/scripts/wd14_img2img.py` with EXACTLY:
```python
"""img2img inline auto-tagger/captioner: WD14 tags or Florence-2 NL caption -> prompt."""
import sys
from pathlib import Path

import gradio as gr
from modules import scripts, script_callbacks

_scripts_dir = str(Path(__file__).resolve().parent)
if _scripts_dir not in sys.path:                      # guard against duplicate inserts
    sys.path.insert(0, _scripts_dir)
try:
    import wd14_onnx  # noqa: E402
except Exception as _imp_err:  # noqa: BLE001 — keep the extension alive if import fails
    wd14_onnx = None
    print(f"[WD14 img2img] failed to import wd14_onnx: {_imp_err}")
try:
    import florence_caption  # noqa: E402
except Exception as _cap_err:  # noqa: BLE001
    florence_caption = None
    print(f"[WD14 img2img] failed to import florence_caption: {_cap_err}")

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


def _run_tagging(image, threshold, include_char):
    if wd14_onnx is None:
        return gr.update(), "WD14: module not loaded (see console)"
    if image is None:
        return gr.update(), "WD14: no image loaded"
    try:
        pairs = wd14_onnx.get_tagger().tag(image, float(threshold), bool(include_char))
        tags = wd14_onnx.format_tags(pairs)
        # Replace mode: overwrite the prompt with the fresh tags.
        return gr.update(value=tags), f"WD14: wrote {len(pairs)} tags"
    except Exception as e:  # noqa: BLE001
        print(f"[WD14 img2img] error: {e}")
        return gr.update(), f"WD14 error: {e}"


def _run_caption(image, task):
    if florence_caption is None:
        return gr.update(), "Florence: module not loaded (see console)"
    if image is None:
        return gr.update(), "Florence: no image loaded"
    try:
        text = florence_caption.get_captioner().caption(image, task)
        # Replace mode: overwrite the prompt with the natural-language caption.
        return gr.update(value=text), "Florence: caption written"
    except Exception as e:  # noqa: BLE001
        print(f"[WD14 img2img] caption error: {e}")
        return gr.update(), f"Florence error: {e}"


class WD14Script(scripts.Script):
    def title(self):
        return "WD14 img2img Tagger"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if is_img2img else False

    def ui(self, is_img2img):
        if not is_img2img:
            return []
        with gr.Accordion("\U0001f3f7️ Auto Tagger / Caption", open=False):
            run_btn = gr.Button("Tag → Prompt", elem_id="wd14_i2i_run", variant="secondary")
            threshold = gr.Slider(0.0, 1.0, value=0.35, step=0.01, label="Threshold")
            include_char = gr.Checkbox(value=True, label="Include character tags")
            caption_btn = gr.Button("Caption → Prompt", elem_id="florence_i2i_run", variant="secondary")
            caption_task = gr.Dropdown(
                choices=["<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"],
                value="<MORE_DETAILED_CAPTION>",
                label="Caption detail",
            )
            status = gr.HTML("")
        if _state["prompt"] is not None and _state["image"] is not None:
            run_btn.click(
                fn=_run_tagging,
                inputs=[_state["image"], threshold, include_char],
                outputs=[_state["prompt"], status],
            )
            caption_btn.click(
                fn=_run_caption,
                inputs=[_state["image"], caption_task],
                outputs=[_state["prompt"], status],
            )
        else:
            print("[WD14 img2img] WARN: prompt/image components not captured")
        return [run_btn, threshold, include_char, caption_btn, caption_task, status]
```

- [ ] **Step 2: Syntax check**

Run: `<VENV_PY> -m py_compile scripts/wd14_img2img.py` → expect exit 0, no output.

- [ ] **Step 3: Commit**

```bash
git add scripts/wd14_img2img.py
git commit -q -m "feat: add Florence caption button + dropdown to img2img accordion"
```

---

### Task 3: Toprow button + MutationObserver in `wd14_button.js`

**Files:**
- Modify (full rewrite): `EXT/javascript/wd14_button.js`

**Interfaces:**
- Consumes DOM ids: `#img2img_style_apply`, `#wd14_i2i_run`, `#florence_i2i_run`.
- Produces: `#wd14_i2i_toprow_btn` (🏷️) and `#florence_i2i_toprow_btn` (💬) in the toprow; both re-inserted on any re-render.

Verified by manual integration; static gate: `node --check` (skip if node absent).

- [ ] **Step 1: Replace the JS**

Overwrite `EXT/javascript/wd14_button.js` with EXACTLY:
```javascript
(function () {
  function ensureToprowButton(id, label, title, targetSelector, afterEl) {
    const app = gradioApp();
    if (!app) return null;
    const existing = app.querySelector("#" + id);
    if (existing) return existing;
    if (!afterEl) return null;
    const btn = document.createElement("button");
    btn.id = id;
    btn.className = afterEl.className;          // match neighbour ToolButton styling
    btn.textContent = label;
    btn.title = title;
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      const real = gradioApp().querySelector(targetSelector);
      if (real) real.click();
    });
    afterEl.parentNode.insertBefore(btn, afterEl.nextSibling);
    return btn;
  }

  function refreshButtons() {
    const app = gradioApp();
    if (!app) return;
    const stylesBtn = app.querySelector("#img2img_style_apply");
    if (!stylesBtn) return;
    const wd14 = ensureToprowButton(
      "wd14_i2i_toprow_btn", "🏷️",
      "WD14: tag the loaded img2img image into the prompt",
      "#wd14_i2i_run", stylesBtn
    );
    ensureToprowButton(
      "florence_i2i_toprow_btn", "💬",
      "Florence-2: natural-language caption into the prompt",
      "#florence_i2i_run", wd14 || stylesBtn
    );
  }

  let _observer = null;
  function installObserver() {
    if (_observer) return;
    const app = gradioApp();
    if (!app) return;
    _observer = new MutationObserver(function () { refreshButtons(); });
    _observer.observe(app, { childList: true, subtree: true });
  }

  if (typeof onUiLoaded === "function") {
    onUiLoaded(function () { refreshButtons(); installObserver(); });
  }
  if (typeof onUiUpdate === "function") onUiUpdate(refreshButtons);
})();
```

- [ ] **Step 2: Syntax check (if node available)**

Run: `node --check javascript/wd14_button.js` → expect no output (exit 0). If `node` is not installed, skip and visually confirm braces/parens balance.

- [ ] **Step 3: Commit**

```bash
git add javascript/wd14_button.js
git commit -q -m "feat: inject Florence toprow button + MutationObserver persistence"
```

---

### Task 4: README update + acceptance + final review

**Files:**
- Modify: `EXT/README.md`

- [ ] **Step 1: Update README**

Replace the top description block of `EXT/README.md` and add a caption section. Set the intro to:
```markdown
# WD14 + Florence img2img Inline Tagger/Captioner (Forge Classic Neo)

Adds two buttons to the img2img toprow (next to "Apply styles"):
- 🏷️ **WD14** — booru-style tags (`SmilingWolf/wd-eva02-large-tagger-v3`, ONNX).
- 💬 **Florence-2** — natural-language caption (`microsoft/Florence-2-large`), ideal for Flux-style models.

Both **replace** the img2img prompt with the result.
```
And add this section before `## Tests`:
```markdown
## Florence-2 caption (💬)
img2img → load image → click 💬 (or "Caption → Prompt" in the "🏷️ Auto Tagger / Caption"
accordion). The **Caption detail** dropdown picks `<CAPTION>` / `<DETAILED_CAPTION>` /
`<MORE_DETAILED_CAPTION>` (default). Model loads on CPU and shuttles to GPU per caption,
freeing VRAM afterward (8 GB-friendly); first caption downloads ~1.5 GB.
```

- [ ] **Step 2: Run the fast tests (no regression)**

```bash
<VENV_PY> tests/test_wd14_onnx.py
<VENV_PY> tests/test_florence_caption.py
```
Expected: `All 6 tests passed.` and `All 2 tests passed.`

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -q -m "docs: document Florence caption button"
```

- [ ] **Step 4: Manual Forge acceptance (controller-run)**

Restart Forge, hard-refresh the browser. In img2img: confirm the toprow shows `[📋][🏷️][💬]`;
load an image; click 💬 → prompt is replaced with a natural-language caption; change the
**Caption detail** dropdown and re-click → caption length changes; empty-canvas click shows
`Florence: no image loaded`; switch tabs and back → both buttons persist (observer).

---

## Self-Review

**Spec coverage:** Florence-2-large + trust_remote_code (Task 1) ✓; three tasks + default MORE_DETAILED (Task 1 `VALID_TASKS`, Task 2 dropdown) ✓; CPU-resident + GPU-shuttle + empty_cache + CUDA→CPU/OOM fallback (Task 1 `caption`) ✓; fp16/fp32 (Task 1) ✓; replace mode (Task 2 `_run_caption`) ✓; accordion rename (Task 2) ✓; reuse single `_state` capture (Task 2 — no new `on_after_component`) ✓; defensive import (Task 2) ✓; 2nd toprow button + MutationObserver (Task 3) ✓; smoke + unit tests (Task 1) ✓; README (Task 4) ✓; out-of-scope items absent ✓.

**Placeholder scan:** no TBD/TODO; every code step is complete; tests assert real behavior.

**Type consistency:** `caption(pil, task) -> str` defined in Task 1, called identically in Task 2; `get_captioner()` matches; elem_ids `florence_i2i_run` (Task 2) and `#florence_i2i_run` (Task 3) match; dropdown values are exactly the `VALID_TASKS` strings used for `post_process_generation` indexing.
```
