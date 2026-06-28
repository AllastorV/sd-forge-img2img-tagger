"""Pure WD14 ONNX tagging helpers. No Gradio/webui imports — unit-testable."""
from __future__ import annotations

import csv

MODEL_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"
GENERAL_CAT = 0
CHARACTER_CAT = 4
RATING_CAT = 9


def load_labels(csv_path):
    names, cats = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names.append(row["name"])
            cats.append(int(row["category"]))
    return names, cats


def filter_tags(probs, names, cats, threshold, include_char):
    out = []
    for i, name in enumerate(names):
        cat = cats[i]
        if cat == RATING_CAT:
            continue
        if cat == CHARACTER_CAT and not include_char:
            continue
        if cat not in (GENERAL_CAT, CHARACTER_CAT):
            continue
        score = float(probs[i])
        if score >= threshold:
            out.append((name, score))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def _is_emoticon(tag):
    return len(tag) <= 3 and not any(c.isalnum() for c in tag.replace("_", ""))


def format_tags(pairs):
    formatted = []
    for name, _ in pairs:
        tag = name if _is_emoticon(name) else name.replace("_", " ")
        tag = tag.replace("(", r"\(").replace(")", r"\)")
        formatted.append(tag)
    return ", ".join(formatted)


def build_prompt(current, tags):
    current = current or ""
    if not tags:
        return current
    if current.strip():
        return current.rstrip().rstrip(",") + ", " + tags
    return tags
