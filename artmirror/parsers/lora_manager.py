"""Read LoRA Manager loader widgets and connected stack inputs."""

import json
import math
import re

LOADERS = {"Lora Loader (LoraManager)", "LoRA Text Loader (LoraManager)"}
STACKERS = {"Lora Stacker (LoraManager)", "Lora Stack Combiner (LoraManager)"}
_SYNTAX = re.compile(r"<lora:([^:>]+):([^:>]+)(?::([^:>]+))?(?::LBW=[^>]+)?>", re.IGNORECASE)


def _structured(value):
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if isinstance(value, dict):
        value = value.get("__value__")
    if isinstance(value, list) and all(isinstance(entry, dict) for entry in value):
        return value
    return None


def _weights(name, model, clip=None):
    try:
        model = float(model)
        clip = model if clip is None else float(clip)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(name, str) and name.strip() and math.isfinite(model) and math.isfinite(clip) and (model or clip):
        return name.strip(), round(model, 4), round(clip, 4)
    return None


def entries(node, is_ui, text_from_input):
    """Return enabled entries. The widget data takes precedence over its text."""
    kind = node.get("type") if is_ui else node.get("class_type")
    if kind == "Lora Stack Combiner (LoraManager)":
        return []
    widgets = node.get("widgets_values")
    widgets = widgets if isinstance(widgets, list) else []
    if is_ui:
        values = [_structured(value) for value in widgets]
        structured = next((value for value in values if value is not None), None)
    else:
        structured = _structured(node["inputs"].get("loras"))
    if structured is not None:
        return [
            weights for entry in structured if entry.get("active") is True
            if (weights := _weights(entry.get("name"), entry.get("strength"), entry.get("clipStrength")))
        ]
    field = "lora_syntax" if kind == "LoRA Text Loader (LoraManager)" else "text"
    text = text_from_input(field)
    if not text and is_ui:
        text = next((value for value in widgets if isinstance(value, str) and "<lora:" in value.lower()), "")
    return [
        weights for name, model, clip in _SYNTAX.findall(text)
        if (weights := _weights(name, model, None if not clip or clip.upper().startswith("LBW=") else clip))
    ]
