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
