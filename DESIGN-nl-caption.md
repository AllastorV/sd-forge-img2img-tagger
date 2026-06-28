# Florence-2 Natural-Language Caption Button — Design

**Date:** 2026-06-28
**Target:** sd-webui-forge-classic-neo (Forge Classic Neo, Python 3.13, torch 2.11+cu130, transformers 4.56.2)
**Status:** Approved design, ready for implementation plan
**Extends:** the existing `sd-forge-wd14-img2img` extension (WD14 tag button).

## Goal

Add a SECOND img2img toprow button, next to the existing WD14 🏷️ button, that runs a
natural-language image captioner (Florence-2) on the loaded init image and writes the
caption into the img2img prompt (replace mode). Natural-language prompts suit Flux-style
models, which prefer prose over booru tags.

## Locked decisions

| Decision | Value |
|----------|-------|
| Model | `microsoft/Florence-2-large` via `transformers` (`trust_remote_code=True`) |
| Detail levels | dropdown: `<CAPTION>` / `<DETAILED_CAPTION>` / `<MORE_DETAILED_CAPTION>`, default `<MORE_DETAILED_CAPTION>` |
| VRAM strategy | model cached on CPU (loaded once); per-caption move to GPU → generate → move back to CPU + `torch.cuda.empty_cache()`. CUDA→CPU fallback on absence/OOM. |
| dtype | float16 on CUDA, float32 on CPU |
| Prompt write mode | replace (overwrite the prompt), consistent with the WD14 button |
| Accordion | rename `🏷️ WD14 Tagger` → `🏷️ Auto Tagger / Caption` (now hosts both tools) |

## Existing extension facts (reuse, do not duplicate)

- `scripts/wd14_img2img.py` already registers ONE `on_after_component` callback that captures
  `img2img_prompt` (textbox) and the init image (`logical_image_background` component) into a
  module-level `_state`. The new button MUST reuse this same `_state` — do NOT add a second capture.
- The WD14 real button is `gr.Button(elem_id="wd14_i2i_run")` inside the accordion; the JS file
  `javascript/wd14_button.js` injects a toprow mirror (`#wd14_i2i_toprow_btn`) after
  `#img2img_style_apply` and forwards clicks to `#wd14_i2i_run`.
- `wd14_onnx` is imported defensively (`try/except`, sets `None` on failure) — mirror this for the
  new captioner module.
- Replace-mode `_run_tagging` returns `(gr.update(value=tags), status)`.
- torch 2.11+cu130 (CUDA available), transformers 4.56.2, einops + timm present (Florence-2 deps).

## Observed bug folded into this work

The toprow button intermittently disappears after a Forge restart / browser reconnect (JS
re-run/timing race; current JS relies only on `onUiLoaded` + `onUiUpdate`). This work hardens the
JS with a `MutationObserver` so BOTH toprow buttons are re-inserted whenever the toprow re-renders.

## File layout

```
extensions/sd-forge-wd14-img2img/
  scripts/florence_caption.py   # NEW: isolated Florence-2 inference (no Gradio)
  scripts/wd14_img2img.py       # EXTEND: + caption button, dropdown, _run_caption, wiring; rename accordion
  javascript/wd14_button.js     # EXTEND: + 2nd toprow button (#florence_i2i_toprow_btn) + MutationObserver
  tests/test_florence_caption.py  # NEW: smoke test (downloads model)
```

## Component 1 — `scripts/florence_caption.py` (isolated, no Gradio)

No `modules`/Gradio imports. Heavy imports (torch, transformers) are lazy (inside methods) so the
extension load stays cheap.

- `MODEL_REPO = "microsoft/Florence-2-large"`
- `VALID_TASKS = ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>")`
- `class Captioner`:
  - `_ensure_loaded()`: lazy. `from transformers import AutoModelForCausalLM, AutoProcessor`. Load
    `model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, trust_remote_code=True, torch_dtype=torch.float32)`
    and `processor = AutoProcessor.from_pretrained(MODEL_REPO, trust_remote_code=True)`. Keep model on
    **CPU** after load. Store `self._model`, `self._processor`. Cached (load once).
  - `caption(pil, task) -> str`:
    - Validate `task in VALID_TASKS` (else raise ValueError).
    - `import torch`. `use_cuda = torch.cuda.is_available()`.
    - `device = "cuda" if use_cuda else "cpu"`, `dtype = torch.float16 if use_cuda else torch.float32`.
    - Move model to `device`/`dtype` (`self._model.to(device, dtype)`); build inputs
      `self._processor(text=task, images=pil.convert("RGB"), return_tensors="pt")` then move input
      tensors to `device` (pixel_values to `dtype`).
    - `with torch.no_grad(): generated_ids = self._model.generate(input_ids=..., pixel_values=...,
      max_new_tokens=1024, num_beams=3, do_sample=False)`.
    - `text = self._processor.batch_decode(generated_ids, skip_special_tokens=False)[0]`.
    - `parsed = self._processor.post_process_generation(text, task=task, image_size=(pil.width, pil.height))`.
    - Result = `parsed[task]` (a string). `return result.strip()`.
    - `finally`: move model back to CPU (`self._model.to("cpu")`) and, if `use_cuda`,
      `torch.cuda.empty_cache()`. This frees VRAM between captions.
    - On a CUDA OOM (`torch.cuda.OutOfMemoryError` or RuntimeError mentioning "out of memory"):
      empty cache, retry once on CPU (`device="cpu", dtype=float32`).
- `@lru_cache(maxsize=1) def get_captioner() -> Captioner`.

Rationale for CPU-resident + GPU-shuttle: avoids re-reading 1.5 GB from disk every click while
keeping VRAM free for Flux generation between captions (satisfies the 8 GB constraint).

## Component 2 — `scripts/wd14_img2img.py` (extend)

- Defensive sibling import:
  ```python
  try:
      import florence_caption
  except Exception as _e:
      florence_caption = None
      print(f"[WD14 img2img] failed to import florence_caption: {_e}")
  ```
- Rename the accordion label to `🏷️ Auto Tagger / Caption`.
- Inside the same accordion, add (after the WD14 controls):
  - `caption_btn = gr.Button("Caption → Prompt", elem_id="florence_i2i_run", variant="secondary")`
  - `caption_task = gr.Dropdown(choices=["<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"],
    value="<MORE_DETAILED_CAPTION>", label="Caption detail")`
- `_run_caption(image, task)`:
  - `if florence_caption is None: return gr.update(), "Florence: module not loaded (see console)"`
  - `if image is None: return gr.update(), "Florence: no image loaded"`
  - `try: text = florence_caption.get_captioner().caption(image, task); return gr.update(value=text),
    "Florence: caption written"`
  - `except Exception as e: print(...); return gr.update(), f"Florence error: {e}"`
- Wire inside `ui()` (only when both `_state["prompt"]` and `_state["image"]` captured):
  ```python
  caption_btn.click(fn=_run_caption, inputs=[_state["image"], caption_task],
                    outputs=[_state["prompt"], status])
  ```
  (reuses the same `status` HTML and `_state` as the WD14 button.)
- Add the two new components to the returned control list.

## Component 3 — `javascript/wd14_button.js` (extend + harden)

- Generalize insertion into a helper `ensureToprowButton(id, label, title, targetGradioId)` that
  creates the toprow button if missing and wires its click to `gradioApp().querySelector(targetGradioId).click()`.
- Keep the WD14 button (`#wd14_i2i_toprow_btn` → `#wd14_i2i_run`, 🏷️).
- Add the caption button (`#florence_i2i_toprow_btn` → `#florence_i2i_run`, 💬), inserted immediately
  after the WD14 button so order is: [📋 styles][🏷️ WD14][💬 caption].
- `refreshButtons()` calls both ensures. Register on `onUiLoaded` and `onUiUpdate` (as today), AND
  attach a `MutationObserver` on `gradioApp()` (subtree childList) that calls `refreshButtons()` so
  both buttons survive any toprow re-render — fixes the disappearing-button bug. Guard against
  redundant observers (install once).

## Data flow

```
load image into img2img init canvas
  → click toprow 💬 (JS) → JS clicks #florence_i2i_run
  → _run_caption(init_img.background PIL, task)
  → florence_caption.caption(): model CPU→GPU, generate, GPU→CPU + empty_cache
  → replace #img2img_prompt with the caption ; status "Florence: caption written"
```

## Error handling

- Module import failure (transformers missing / remote code error) → captioner module is `None`,
  button shows "module not loaded", prompt untouched.
- No image → "Florence: no image loaded", no-op.
- Model download failure (offline) → caught, status shows error, prompt untouched.
- CUDA OOM → empty cache, retry once on CPU; if still failing, status shows error.
- Any other exception → caught, printed to console, status shows message, prompt untouched.

## Testing

- **`tests/test_florence_caption.py` smoke test** (downloads ~1.5 GB on first run): caption a
  synthetic RGB image with `<MORE_DETAILED_CAPTION>`; assert a non-empty `str` is returned and that
  it contains at least one space (i.e., a phrase, not a single token). Print the device used.
- **Manual integration** in Forge: img2img → load image → toprow shows [🏷️][💬] → click 💬 →
  prompt replaced with a natural-language caption; dropdown detail level changes caption length;
  empty-canvas click is a safe no-op; switching tabs/re-rendering keeps both buttons (observer).

## Out of scope (YAGNI)

- Other captioners (JoyCaption, moondream, Qwen-VL).
- txt2img tab; batch/folder captioning.
- Free-form VQA / custom Florence task prompts (region, OCR, grounding) — caption tasks only.
- Combining WD14 tags + caption into one prompt (separate buttons; user picks).
- Keeping Florence resident on GPU (rejected for the 8 GB VRAM constraint).

## Integration risks

1. Florence-2 `trust_remote_code` under transformers 4.56.2 — the model ships custom modeling code;
   verify it loads (some versions warn about `flash_attn`; Florence-2 falls back to eager attention
   when flash-attn is absent). The smoke test is the gate.
2. CPU↔GPU model shuttling per call adds latency (~0.3–1 s) but avoids disk reload and keeps VRAM
   free; acceptable for a manual button.
3. `post_process_generation` returns a dict keyed by the EXACT task string — index with the same
   `task` value passed in (the dropdown supplies one of the three valid tokens).
```
