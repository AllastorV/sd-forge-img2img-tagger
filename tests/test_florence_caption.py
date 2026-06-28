import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from PIL import Image
import florence_caption as fc


def test_valid_tasks_constant():
    assert fc.VALID_TASKS == ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>")


def test_invalid_task_raises_without_loading():
    cap = fc.get_captioner()
    img = Image.new("RGB", (32, 32), (0, 0, 0))
    raised = False
    try:
        cap.caption(img, "<BOGUS>")
    except ValueError:
        raised = True
    assert raised
    assert cap._model is None  # invalid task must NOT trigger a model load


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
