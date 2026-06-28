<div align="center">

# 🏷️ SD Forge img2img Tagger & Captioner 💬

### One-click **WD14 booru tagging** + **Florence-2 natural-language captioning** — right inside the img2img toprow.

A lightweight [Stable Diffusion WebUI **Forge**](https://github.com/Haoming02/sd-webui-forge-classic) extension that turns any loaded img2img image into a prompt — booru tags for anime/LoRA workflows, or rich natural-language captions for **Flux**-style models — with a single button.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/AllastorV/sd-forge-img2img-tagger?style=social)](https://github.com/AllastorV/sd-forge-img2img-tagger)
![Forge](https://img.shields.io/badge/SD%20WebUI-Forge%20Classic%20Neo-8A2BE2)
![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-GPU-005CED?logo=onnx&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.56-FFD21E)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)

</div>

---

## ✨ Features

- 🏷️ **WD14 tagging** — booru-style tags via [`SmilingWolf/wd-eva02-large-tagger-v3`](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) (ONNX, GPU-accelerated). Perfect for anime prompts and **LoRA dataset** tagging.
- 💬 **Florence-2 captioning** — natural-language descriptions via [`microsoft/Florence-2-large`](https://huggingface.co/microsoft/Florence-2-large). Ideal for **Flux**, SD3, and other models that prefer prose over tags.
- ⚡ **Two toprow buttons**, right next to *Apply styles* — no tab switching, no copy-paste.
- 🎚️ **Tunable** — WD14 confidence threshold + character-tag toggle; three caption detail levels (`<CAPTION>` / `<DETAILED_CAPTION>` / `<MORE_DETAILED_CAPTION>`).
- 🧠 **8 GB-VRAM friendly** — Florence-2 lives on CPU and shuttles to the GPU only during inference, freeing VRAM for your checkpoint (even Flux).
- 📌 **Persistent buttons** — a `MutationObserver` re-injects the toolbar buttons across UI re-renders and theme reloads, so they never vanish.

---

## 🧩 Compatibility — built for **Forge Classic Neo**

> ✅ **Developed and verified on [Stable Diffusion WebUI Forge — Classic *Neo*](https://github.com/Haoming02/sd-webui-forge-classic).**

This extension targets the **Neo** branch specifically and works where many older WD14/captioner extensions break:

| Component | Verified |
|-----------|----------|
| **Forge** | Classic **Neo** branch |
| **Python** | 3.13 (3.10+ compatible) |
| **PyTorch** | 2.11 + CUDA |
| **transformers** | **4.56** |

**Why it matters:** Forge Neo replaced the legacy img2img image widget with **`ForgeCanvas`** and ships **transformers 4.56**, which break the usual integrations. This extension:
- reads the init image through the `ForgeCanvas` API (no fragile `elem_id` assumptions), and
- ships the two-line Florence-2 compatibility shim for transformers 4.56 (`attn_implementation="eager"` + `use_cache=False`) so captioning actually runs instead of crashing on `_supports_sdpa` / cache errors.

---

## 📦 Installation

```bash
cd sd-webui-forge-classic-neo/extensions
git clone https://github.com/AllastorV/sd-forge-img2img-tagger.git
```

Restart Forge. Models download automatically on first use (WD14 ~1.2 GB, Florence-2 ~1.5 GB → HuggingFace cache).

> Requires packages already present in the Forge venv: `onnxruntime`, `huggingface_hub`, `transformers`, `torch`, `opencv`, `numpy`, `Pillow`.

---

## 🚀 Usage

1. Open the **img2img** tab and load an image into the canvas.
2. In the toprow you'll see **[📋] [🏷️] [💬]**:
   - **🏷️** → WD14 booru tags
   - **💬** → Florence-2 natural-language caption
3. The prompt is **replaced** with the result. (Settings live in the *🏷️ Auto Tagger / Caption* accordion.)

| Button | Output | Best for |
|--------|--------|----------|
| 🏷️ WD14 | `1girl, long hair, looking at viewer, ...` | anime models, LoRA datasets, booru prompts |
| 💬 Florence-2 | `A young woman with long hair stands in a sunlit room, ...` | Flux, SD3, photoreal, descriptive prompts |

---

## ⚙️ Settings

**WD14** — *Threshold* (default `0.35`) · *Include character tags* (on; rating tags always excluded). Tags are SD-formatted: `underscores → spaces`, escaped parens `\(` `\)`, emoticons preserved.

**Florence-2** — *Caption detail* dropdown: `<CAPTION>` (short) · `<DETAILED_CAPTION>` (medium) · `<MORE_DETAILED_CAPTION>` (long, default).

---

## 🎯 Use cases

- **Flux / SD3 prompting** — generate rich natural-language prompts from a reference image.
- **LoRA / fine-tune dataset captioning** — tag or caption training images without leaving Forge.
- **Prompt reverse-engineering** — recover a usable prompt from any picture.

---

## 🙏 Credits

- [SmilingWolf](https://huggingface.co/SmilingWolf) — WD EVA02-Large Tagger v3
- [Microsoft](https://huggingface.co/microsoft/Florence-2-large) — Florence-2
- [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) — SD WebUI Forge Classic / Neo

## 📄 License

[MIT](LICENSE) © 2026 cavas

---

<div align="center">

<sub><b>Keywords:</b> stable diffusion · sd webui forge · forge classic neo · wd14 tagger · wd-eva02 · florence-2 · image captioning · img2img · auto tagging · booru tags · flux prompt · lora dataset captioning · onnx · gradio extension</sub>

</div>
