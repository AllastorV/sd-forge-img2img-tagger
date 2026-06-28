# WD14 + Florence img2img Inline Tagger/Captioner (Forge Classic Neo)

Adds two buttons to the img2img toprow (next to "Apply styles"):
- 🏷️ **WD14** — booru-style tags (`SmilingWolf/wd-eva02-large-tagger-v3`, ONNX).
- 💬 **Florence-2** — natural-language caption (`microsoft/Florence-2-large`), ideal for Flux-style models.

Both **replace** the img2img prompt with the result.

## Usage
1. img2img → load an image into the init-image canvas.
2. Click 🏷️ (WD14 tags) or 💬 (Florence caption) in the toprow — or use the
   **Tag → Prompt** / **Caption → Prompt** buttons inside the
   "🏷️ Auto Tagger / Caption" accordion.
3. The prompt is replaced with the result.

## WD14 tags (🏷️)
- Settings: **Threshold** (default 0.35), **Include character tags** (default on; rating always excluded).
- Format: underscores→spaces, escaped parens (`\(` `\)`); pure emoticons (e.g. `^_^`) keep underscores.

## Florence-2 caption (💬)
- **Caption detail** dropdown: `<CAPTION>` / `<DETAILED_CAPTION>` / `<MORE_DETAILED_CAPTION>` (default).
- Model loads on CPU and shuttles to GPU per caption, then frees VRAM (8 GB-friendly).
- Compatible with transformers 4.56 via `attn_implementation="eager"` + `use_cache=False`.

## Requirements
Already present in the Forge Neo venv: onnxruntime, huggingface_hub, opencv, numpy,
Pillow, torch, transformers. First WD14 click downloads ~1.2 GB; first Florence click
downloads ~1.5 GB to the HuggingFace cache.

## Notes
- Both tools are independent of the separate wd14-tagger tab extension.
- Toprow buttons are re-inserted on UI re-render via a MutationObserver (survive tab
  switches / theme re-renders).

## Tests
- `venv\Scripts\python.exe tests\test_wd14_onnx.py` — WD14 pure logic (fast, no model).
- `venv\Scripts\python.exe tests\test_florence_caption.py` — Florence task validation (fast, no model).
- `venv\Scripts\python.exe tests\test_integration_smoke.py` — WD14, downloads model.
- `venv\Scripts\python.exe tests\test_florence_smoke.py` — Florence, downloads model.

## Files
- `scripts/wd14_onnx.py` — WD14 ONNX inference (load, preprocess, tag, format).
- `scripts/florence_caption.py` — Florence-2 captioner (CPU-resident, GPU-shuttle).
- `scripts/wd14_img2img.py` — webui integration (component capture, accordion UI, wiring).
- `javascript/wd14_button.js` — toprow button injection + MutationObserver persistence.
