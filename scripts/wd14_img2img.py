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
