"""Smoke test. FIRST RUN downloads ~1.2GB model to the HuggingFace cache."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from PIL import Image
import wd14_onnx as w

tagger = w.get_tagger()
pairs = tagger.tag(Image.new("RGB", (448, 448), (128, 128, 128)), 0.35, True)
print("providers:", tagger._session.get_providers())
print("tags returned:", len(pairs))
assert isinstance(pairs, list)
for name, score in pairs:
    assert 0.0 <= score <= 1.0, (name, score)
print("SMOKE OK")
