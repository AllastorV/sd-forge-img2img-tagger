"""img2img inline WD14 tagger: toprow button -> tag init image -> append to prompt."""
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
    if wd14_onnx is None:
        return gr.update(), "WD14: module not loaded (see console)"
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
