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
        # attn_implementation="eager": Florence-2's remote code predates transformers'
        # SDPA dispatch (it lacks `_supports_sdpa`); eager avoids that init path.
        self._model = AutoModelForCausalLM.from_pretrained(
            MODEL_REPO, trust_remote_code=True, dtype=torch.float32,
            attn_implementation="eager",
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
            # use_cache=False: Florence-2's remote prepare_inputs_for_generation expects
            # the legacy tuple cache; transformers 4.56 passes a Cache object that breaks
            # it. Disabling the kv-cache keeps past_key_values None and avoids that path.
            generated_ids = self._model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
                use_cache=False,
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
