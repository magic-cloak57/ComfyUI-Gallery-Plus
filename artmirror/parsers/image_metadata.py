"""Read generation metadata stored in image containers and text sidecars."""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

_FIELDS = {"prompt", "workflow", "parameters", "negative_prompt", "positive_prompt"}
_PARAMETERS = re.compile(r"(?im)^\s*Steps:\s*\d+[^\n]*,\s*(?:Sampler|CFG scale|Seed|Size):")
_NEGATIVE = re.compile(r"(?im)^\s*(?:Negative prompt|负面提示词|负向提示词)\s*[:：]\s*")
_POSITIVE = re.compile(r"(?i)^(?:Positive prompt|Prompt|正面提示词|正向提示词)\s*[:：]\s*")


def _decode_text(value) -> str:
    if isinstance(value, str):
        return value.rstrip("\x00").strip()
    if not isinstance(value, bytes):
        return ""
    if value.startswith(b"UNICODE\x00"):
        payload = value[8:]
        if payload.startswith((b"\xff\xfe", b"\xfe\xff")):
            return payload.decode("utf-16", errors="replace").rstrip("\x00").strip()
        encoding = "utf-16-le" if payload[1:2] == b"\x00" else "utf-16-be"
        return payload.decode(encoding, errors="replace").rstrip("\x00").strip()
    if value.startswith(b"ASCII\x00\x00\x00"):
        value = value[8:]
    return value.decode("utf-8-sig", errors="replace").rstrip("\x00").strip()


def read_container_metadata(img: Image.Image) -> dict[str, str]:
    chunks = {key.lower(): val for key, val in img.info.items() if key.lower() in _FIELDS}
    if img.format == "PNG":
        chunks.update({key.lower(): val for key, val in img.text.items() if key.lower() in _FIELDS})

    try:
        exif = img.getexif()
        tags = {**exif, **exif.get_ifd(34665)}
    except (OSError, ValueError, TypeError, SyntaxError):
        tags = {}
    for tag, value in tags.items():
        if tag in (34665, 34853):
            continue
        value = _decode_text(value)
        prefix, separator, payload = value.partition(":")
        key = prefix.strip().lower().replace(" ", "_")
        if separator and key in _FIELDS and payload.strip():
            chunks.setdefault(key, payload.strip())
        elif (tag == 37510 and value) or (tag == 270 and _PARAMETERS.search(value)):
            chunks.setdefault("parameters", value)
    return chunks


def split_prompt_text(text: str) -> tuple[str, str]:
    """Split plain text or a generation-parameters block into prompts."""
    text = text.strip()
    params = _PARAMETERS.search(text)
    if params:
        text = text[:params.start()].strip()
    negative = _NEGATIVE.search(text)
    if negative:
        return _POSITIVE.sub("", text[:negative.start()].strip()), text[negative.end():].strip()
    return _POSITIVE.sub("", text), ""


def read_sidecar(path: Path) -> str:
    with path.open("rb") as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        return ""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16").strip()
    try:
        return data.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return data.decode("gb18030").strip()
