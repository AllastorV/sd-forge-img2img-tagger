# WD14 img2img Inline Tagger (Forge Classic Neo)

Adds a 🏷️ button to the img2img toprow (next to "Apply styles"). Click it to tag the
loaded init image with WD14 (`SmilingWolf/wd-eva02-large-tagger-v3`, ONNX) and
append the tags to the img2img prompt.

## Usage
1. img2img → load an image into the init-image canvas.
2. Click the 🏷️ button in the toprow (or the **Tag → Prompt** button inside the
   "🏷️ WD14 Tagger" accordion).
3. Tags are appended to the positive prompt.

## Settings (img2img → "🏷️ WD14 Tagger" accordion)
- **Threshold** — min confidence, default 0.35.
- **Include character tags** — default on. Rating tags are always excluded.

## Requirements
Already present in the Forge Neo venv: onnxruntime, huggingface_hub, opencv, numpy,
Pillow. First click downloads ~1.2 GB model to the HuggingFace cache.

### GPU note
The extension requests `CUDAExecutionProvider` with CPU fallback. Inside Forge,
torch loads the CUDA runtime first, so the ONNX session can use the GPU. If it falls
back to CPU (tagging takes a few seconds instead of <1s), the onnxruntime CUDA/cuDNN
DLLs for your CUDA version are not on PATH — CPU still works, just slower.

## Behavior
- Tags: general + character (rating excluded). Format: underscores→spaces, escaped
  parens (`\(` `\)`); pure emoticons (e.g. `^_^`) keep underscores.
- Write mode: **append** to the existing prompt (`, ` separator).
- Independent of the separate wd14-tagger tab extension.

## Tests
- `venv\Scripts\python.exe tests\test_wd14_onnx.py` — pure logic (fast, no model).
- `venv\Scripts\python.exe tests\test_integration_smoke.py` — downloads model, smoke run.

## Files
- `scripts/wd14_onnx.py` — pure ONNX inference (load, preprocess, tag, format).
- `scripts/wd14_img2img.py` — webui integration (component capture, accordion UI, wiring).
- `javascript/wd14_button.js` — toprow button injection.
