# WD14 img2img Inline Tagger — Design

**Date:** 2026-06-28
**Target:** sd-webui-forge-classic-neo (Forge Classic Neo, Python 3.13, torch 2.11+cu130)
**Status:** Approved design, ready for implementation plan

## Goal

Add a button to the img2img tab toprow, next to the "Apply all selected styles to
prompts" button (`#img2img_style_apply`). On click: run WD14 tagging on the image
currently loaded in the img2img init-image canvas, and **append** the resulting tags
to the img2img positive prompt textbox (`#img2img_prompt`) in the same tab.

Standalone extension. No dependency on the existing (heavy, TF-based) wd14-tagger
extension. Pure ONNX Runtime inference (GPU), model fetched from HuggingFace.

## Locked decisions

| Decision | Value |
|----------|-------|
| Model | `SmilingWolf/wd-eva02-large-tagger-v3` (best accuracy, 448px input) |
| Prompt write mode | append (preserve existing prompt, add `, tags` at end) |
| Tag format | underscore→space, escape `(` `)` → `\( \)` (SD-standard); keep emoticon tags (e.g. `^_^`) intact |
| Threshold | UI slider, default 0.35 |
| Tag categories | general (0) + character (4); rating (9) excluded |
| Provider | onnxruntime CUDAExecutionProvider, fallback CPU |

## Existing-codebase facts (verified)

- Styles apply button: `modules/ui_toprow.py:140` → `ToolButton(elem_id="img2img_style_apply")`.
- Positive prompt: `ToolButton`/textbox `elem_id="img2img_prompt"`.
- Init image: `modules/ui.py:522` → `init_img = ForgeCanvas(elem_id="img2img_image", no_scribbles=True)`.
  The PIL image is consumed elsewhere as `init_img.background` (ui.py:623, 708).
- `ForgeCanvas` internals (`modules_forge/forge_canvas/canvas.py:124`):
  - `self.block = gr.HTML(elem_id="img2img_image")` ← the elem_id lands on an **HTML block**, not the image.
  - `self.background = LogicalImage(elem_id=<uuid>, elem_classes=["logical_image_background"])` ← the actual image; **no stable elem_id**.
  - `ForgeCanvas(..., numpy=False)` (default) → `background` outputs a **PIL.Image** to click handlers.
- onnxruntime 1.27 present in venv; providers include CUDAExecutionProvider + CPUExecutionProvider. `huggingface_hub`, numpy, Pillow, opencv all present.

## File layout

```
extensions/sd-forge-wd14-img2img/
  scripts/wd14_onnx.py        # pure inference module (no Gradio/webui imports)
  scripts/wd14_img2img.py     # webui integration: component capture, UI, wiring
  javascript/wd14_button.js   # inject toprow button next to #img2img_style_apply
  DESIGN.md
  README.md
```

## Component 1 — `wd14_onnx.py` (pure, independently testable)

No imports from `modules`/Gradio. Inputs PIL, outputs strings. Unit-testable in isolation.

- **Model fetch / load** (lazy singleton):
  - `MODEL_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"`
  - `hf_hub_download(MODEL_REPO, "model.onnx")` and `hf_hub_download(MODEL_REPO, "selected_tags.csv")`.
  - First call downloads (~1.2 GB) to HF cache, then cached. Build `InferenceSession`
    with providers `["CUDAExecutionProvider", "CPUExecutionProvider"]`.
  - Parse `selected_tags.csv` → ordered list of `(name, category)`. Categories: 0=general, 4=character, 9=rating.
  - Determine input side length from `session.get_inputs()[0].shape` (EVA02-large = 448) rather than hardcoding.
- **Preprocess** `preprocess(pil, size) -> np.ndarray[1,size,size,3] float32`:
  - Composite RGBA onto white → RGB.
  - Pad to square (white border), resize to `size×size` (cv2 INTER_AREA/CUBIC per SmilingWolf reference).
  - Convert RGB→BGR, float32, range 0–255 (no /255 normalization — matches SmilingWolf models). NHWC layout.
- **Tag** `tag(pil, threshold, include_char) -> list[(tag, score)]`:
  - Run session → sigmoid probabilities over all tags.
  - Keep general tags with score ≥ threshold; keep character tags ≥ threshold only if `include_char`.
  - Never include rating tags. Sort by score desc.
- **Format** `format_tags(pairs) -> str`:
  - underscore→space, EXCEPT tags that are pure emoticons (length ≤ ~3 and non-alphanumeric, e.g. `^_^`, `>_<`) — keep underscores there.
  - Escape `(`→`\(`, `)`→`\)`.
  - Join with `, `.

## Component 2 — `wd14_img2img.py` (webui integration)

- **Capture components** via `script_callbacks.on_after_component`. Because the init
  image has no stable elem_id, use a create-order flag:
  ```
  state = {"pending_canvas": False, "prompt": None, "image": None}
  def on_after_component(component, **kwargs):
      eid = kwargs.get("elem_id")
      if eid == "img2img_prompt":
          state["prompt"] = component
      elif eid == "img2img_image":          # ForgeCanvas HTML block fires first
          state["pending_canvas"] = True
      else:
          classes = getattr(component, "elem_classes", None) or []
          if state["pending_canvas"] and "logical_image_background" in classes:
              state["image"] = component     # = init_img.background (PIL output)
              state["pending_canvas"] = False
  ```
  Rationale: in `ForgeCanvas.__init__`, `self.block` (elem_id `img2img_image`) is
  created immediately before `self.background` (class `logical_image_background`),
  so the first such background after the block is the init image.
- **UI** via a `scripts.Script` subclass, `ui(self, is_img2img)` returning controls
  only when `is_img2img`. Renders a compact accordion **"🏷️ WD14 Tagger"** in the
  img2img scripts area containing:
  - `gr.Button("Tag → Prompt", elem_id="wd14_i2i_run")` — the real trigger.
  - `gr.Slider(0, 1, value=0.35, step=0.01, label="Threshold")`.
  - `gr.Checkbox(value=True, label="Include character tags")`.
  - (Status line `gr.HTML` for "downloading model…" / "N tags added" / errors.)
- **Wire** the click inside `ui()` (Blocks context is live; toprow already built so
  `state["prompt"]`/`state["image"]` are captured):
  ```
  run_btn.click(
      fn=run_tagging,
      inputs=[state["image"], threshold, include_char, state["prompt"]],
      outputs=[state["prompt"], status_html],
  )
  ```
  `run_tagging(image, threshold, include_char, current_prompt)`:
  - If `image is None` → return prompt unchanged + status "No image loaded".
  - `pairs = wd14_onnx.tag(image, threshold, include_char)`; `tags = format_tags(pairs)`.
  - append: `new = current_prompt + (", " if current_prompt.strip() else "") + tags`.
  - return `new`, status `"Added {len(pairs)} tags"`. Wrap in try/except → status shows error, prompt unchanged.

## Component 3 — `javascript/wd14_button.js` (toprow placement)

Forge auto-loads `javascript/*.js`. Uses `onUiLoaded` / `onUiUpdate` (A1111 globals).

- Find `#img2img_style_apply`. If a mirror button isn't already present, create a
  ToolButton-styled `<button id="wd14_i2i_toprow_btn">🏷️</button>` and insert it
  immediately after the styles-apply button.
- On click → `gradioApp().querySelector("#wd14_i2i_run").click()` (triggers the real
  accordion button / its Gradio handler).
- Guard against duplicate insertion (Gradio re-renders): check existence each
  `onUiUpdate`, re-insert if missing. Idempotent.

## Data flow

```
load image into img2img init canvas
  → click toprow 🏷️ (JS)
  → JS clicks #wd14_i2i_run
  → Gradio calls run_tagging(init_img.background PIL, threshold, include_char, prompt)
  → wd14_onnx.tag() on GPU  →  threshold/category filter  →  format
  → append to #img2img_prompt ; status updated
```

## Error handling

- Model download failure / offline → status HTML shows error; prompt untouched.
- No image → status "No image loaded"; no-op.
- Inference exception → caught, logged to console, status shows message; prompt untouched.
- Provider fallback: if CUDA EP unavailable at session create, onnxruntime falls back to CPU automatically (slower, still works).

## Testing

- **`wd14_onnx.py` unit test** (venv python, no webui): feed a known anime test image,
  assert expected high-confidence tags appear (e.g. `1girl`, `long hair`) and rating
  tags are absent. Assert format escaping (`\(` present when a paren tag exists).
- **Manual integration**: launch Forge → img2img → load image → confirm toprow button
  appears next to styles-apply → click → tags appended to prompt; threshold slider and
  character checkbox affect output; empty-canvas click is a safe no-op.

## Out of scope (YAGNI)

- Model dropdown / multi-model selection (single best model; revisit later if wanted).
- Writing to negative prompt.
- txt2img tab (img2img only).
- Batch/folder tagging (the existing wd14-tagger tab covers that).
- Caching tag results between clicks.

## Integration risks

1. ~~ForgeCanvas image capture~~ — RESOLVED via create-order + `logical_image_background`
   class capture (see Component 2). Verify `state["image"]` is non-None at first click
   during implementation; if capture misses, fall back to matching the first
   `logical_image_background` component seen after the img2img tab root.
2. JS button persistence across Gradio re-renders — handled by idempotent `onUiUpdate` re-insert.
3. EVA02-large preprocessing must match SmilingWolf's exact pipeline (square pad, BGR,
   0–255) or tag quality drops — validate against the unit-test reference image.
```
