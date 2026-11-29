"""ComfyUI 工作流 meta 解析器。

ComfyUI 在每张生成的 PNG 中写入两个文本 chunk：
- ``workflow``：UI 完整图 JSON（含节点坐标/连线，可拖回画布复现）
- ``prompt``：API 格式节点图 JSON（含 class_type / inputs）

chunk 内容通常为 base64 → latin-1 转码后的字符串，读取时需
``base64.b64decode(raw.encode('latin-1'))`` 再 ``json.loads``。
解析口径遵循设计文档 4.1 节：
正面/负面提示词按 KSampler 的正负 conditioning 连接关系区分；
模型 / LoRA / VAE 按节点 class_type 提取；参数从 KSampler 提取。
"""
from __future__ import annotations

import base64
import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from . import lora_manager
from .image_metadata import read_container_metadata, read_sidecar, split_prompt_text

logger = logging.getLogger(__name__)

POSITIVE_NODES = {
    "CLIPTextEncode",
    "CLIPTextEncodeSDXL",
    "CLIPTextEncodeControlNet",
}

# 主模型加载节点的 class_type 全集，兼容各种格式（safetensors/gguf/flux/split unet)
MAIN_MODEL_LOADERS = {
    "CheckpointLoaderSimple", "CheckpointLoader",
    "UnetLoader", "UnetLoaderGGUF",
    "fluxUnetLoaderGGUF", "flux.1UnetLoaderGGUF",
    "UNETLoader",
    "DiTLoader", "DiTLoaderGGUF",
    "Checkpoint Loader (LoraManager)", "Unet Loader (LoraManager)",
}

# LoRA 加载节点兼容不同变种
LORA_LOADERS = {
    "LoraLoader", "LoraLoaderModelOnly",
    "LoraLoaderBlockWeight",
}

# Easy-Use 简易 LoRA 堆（Krea2 / RunningHub 常用）：多槽堆叠节点
EASY_LORA_STACKS = {
    "easy loraStack", "easy loraStackApply",
}

NEGATIVE_LINK = 1  # conditioning 数组下标 1 为 negative

# 提示词最小长度：真实提示词通常为中文/英文且长度超过 10；
# 更短的文本（模型名、文件名、占位标签、参数值等）一律忽略，避免误判为提示词。
MIN_PROMPT_LEN = 10


def _is_prompt_text(t) -> bool:
    """是否为有效提示词候选：去除首尾空白后长度超过 MIN_PROMPT_LEN。"""
    return len(str(t or "").strip()) > MIN_PROMPT_LEN


@dataclass
class ParseResult:
    """一次解析的结果。"""

    prompt_graph: Optional[dict] = None
    workflow: Optional[dict] = None
    prompt: str = ""
    negative_prompt: str = ""
    positive_prompts: list[str] = field(default_factory=list)  # 原生多提示词（正）
    negative_prompts: list[str] = field(default_factory=list)  # 原生多提示词（负）
    model_name: str = ""
    loras: list[str] = field(default_factory=list)
    lora_weights: list[tuple[str, float]] = field(default_factory=list)  # [(name, strength)]
    lora_clip_weights: dict[str, float] = field(default_factory=dict)
    vae: str = ""
    seed: Optional[int] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    sampler: str = ""
    scheduler: str = ""
    denoise: Optional[float] = None
    width: int = 0
    height: int = 0
    error: str = ""


def _load_json(raw: str) -> Optional[Any]:
    """解析 PNG chunk 内容，兼容留底原始 JSON 与 base64-latin1 两种格式。"""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw:
        return None
    # 1) 直接 JSON
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass
    # 2) ComfyUI 常用：base64 编码 JSON，按 latin-1 可逆存储
    try:
        return json.loads(base64.b64decode(raw.encode("latin-1")).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _text_of(node: dict) -> str:
    """取节点输入文本。"""
    value = node.get("inputs", {}).get("text", "")
    return value if isinstance(value, str) else str(value or "")


def _resolve(node_id: str, pin: Any, graph: dict) -> dict | None:
    """从连接引脚解析源节点。引脚形如 [node_id, output_index]。"""
    if not (isinstance(pin, list) and pin and isinstance(pin[0], str)):
        return None
    return graph.get(pin[0])


def _collect_ksamplers(graph: dict) -> list[dict]:
    """收集采样节点（含首尾空白键的兼容写法）。"""
    return [
        n
        for n in graph.values()
        if _cls(n).startswith("KSampler")
    ]


def parse_prompt_graph(graph: dict) -> tuple[str, str]:
    """从 API 图提取正面/负面提示词（多提示词取交集，兼容旧调用）。

    :return: (prompt, negative_prompt) —— 各取列表拼接后的文本
    """
    lists = extract_prompt_lists(graph)
    return _join(lists["positive"]), _join(lists["negative"])


# 采样器（含正负 conditioning，或经 guider 提供）与引导器
SAMPLER_POS_NEG = {
    "KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced",
}
GUIDER_NODES = {"BasicGuider", "CFGGuider", "PerpNeg", "DualCFGGuider"}

PROMPT_ENCODERS = {
    "TextEncodeQwenImage21", "TextEncodeQwenImage21GH", "Easy_QwenEdit2509",
    "TextEncodeQwenImageEdit", "TextEncodeQwenImageEditPlus", "Krea2EditGroundedEncode",
    "TextEncodeKrea2OstrisEdit",
}
DUAL_PROMPT_ENCODERS = {
    "TextEncodeQwenImage21", "TextEncodeQwenImage21GH", "Easy_QwenEdit2509",
}
CONDITIONING_INPUTS = {
    "FluxKontextMultiReferenceLatentMethod": ("conditioning",),
    "FluxGuidance": ("conditioning",),
    "FluxDisableGuidance": ("conditioning",),
    "ReferenceLatent": ("conditioning",),
    "ConditioningSetArea": ("conditioning",),
    "ConditioningSetMask": ("conditioning",),
    "ConditioningCombine": ("conditioning_1", "conditioning_2"),
    "ConditioningConcat": ("conditioning_to", "conditioning_from"),
    "ControlNetApply": ("conditioning",),
    "ControlNetApplyAdvanced": ("positive", "negative"),
}
INDEX_SWITCH_INPUTS = {"easy anythingIndexSwitch": "value", "easy textIndexSwitch": "text"}

# 可承载文本的源节点（文本可能来自其 inputs 或为传递节点）
TEXT_SOURCE_NODES = {
    "CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeControlNet",
    "PrimitiveNode", "StringPrimitive", "easy getNode", "easy setNode",
    "CR Text", "ShowText", "ShowText|pysssss",
    "JjkText", "AnimaStyleExplorer", "CLIPTextEncodeFlux", "Text (LoraManager)",
} | PROMPT_ENCODERS

# 可穿越的传递/开关节点：沿其输入连线继续回溯文本源。
# 注意：不能对所有节点都穿透（否则 ConditioningZeroOut / ControlNet 应用等会把
# conditioning 输入误当文本源，导致负向链路错取正向提示词）；Note/Label 等纯备注
# 装饰节点不参与，避免把说明文字当提示词。
PASSTHROUGH_NODES = {
    "Any Switch", "Any Switch (rgthree)",
    "easy getNode", "easy setNode", "easy anythingEverywhere",
    "Fast Bypasser (rgthree)", "Bypasser (rgthree)", "Fast Groups Bypasser (rgthree)", "Reroute",
}

# 文本联结节点：把多个文本输入拼成一条提示词（只拼在用的文本）
TEXT_MERGE_NODES = {"CR Text Concatenate"}


def _merge_source_texts(graph: dict) -> set[str]:
    """收集文本联结节点的输入源文本（API 格式），这些文本已并入拼接结果，
    不应再作为独立提示词块收集。"""
    merged: set[str] = set()
    for n in graph.values():
        if not isinstance(n, dict) or n.get("class_type", "") not in TEXT_MERGE_NODES:
            continue
        inputs = n.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for i in range(1, 11):
            v = inputs.get(f"text{i}")
            t = _resolve_text(v, graph, 0) if isinstance(v, list) else (
                str(v).strip() if isinstance(v, str) else ""
            )
            if t:
                merged.add(t)
    return merged


def extract_prompt_lists(graph: dict) -> dict:
    """提取提示词列表 {positive: [...], negative: [...]}，兼容 API/UI 两种图。

    - 优先从各采样器/引导器的 positive/negative 引脚回溯到文本源；
    - 再补充未被命中的 CLIPTextEncode / CR Text 等文本节点（启发式正负判定）；
    - 去重、保持出现顺序。
    """
    if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
        return _extract_prompt_lists_ui(graph)

    positives: list[str] = []
    negatives: list[str] = []
    pos_seen = set()
    neg_seen = set()

    def add_pos(t: str):
        t = (t or "").strip()
        if t and t not in pos_seen:
            pos_seen.add(t)
            positives.append(t)

    def add_neg(t: str):
        t = (t or "").strip()
        if t and t not in neg_seen:
            neg_seen.add(t)
            negatives.append(t)

    if not isinstance(graph, dict):
        return {"positive": [], "negative": []}

    # 1) 采样器 / 引导器的正负 conditioning
    cond_nodes = [
        (int(nid) if str(nid).isdigit() else 0, nid, n)
        for nid, n in graph.items()
        if _cls(n).startswith("KSampler") or _cls(n) in SAMPLER_POS_NEG | GUIDER_NODES
    ]
    cond_nodes.sort(key=lambda x: x[0])
    for _rank, _nid, n in cond_nodes:
        inputs = n.get("inputs", {})
        for key in ("positive", "conditioning", "cond1", "cond2"):
            add_pos(_resolve_text(inputs.get(key), graph))
        add_neg(_resolve_text(inputs.get("negative"), graph))

    # 2) 补充未被命中的文本节点（启发式正负）
    #    文本联结（CR Text Concatenate）的输入源，其文本已并入拼接结果，
    #    不应再作为独立正向/负向块收集（否则重复）。
    merge_sources = _merge_source_texts(graph)

    extra = sorted(graph.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0)
    for nid, n in extra:
        cls = n.get("class_type", "")
        if cls not in TEXT_SOURCE_NODES:
            continue
        t = _node_text(n, graph, 0)
        if t in pos_seen or t in neg_seen or t in merge_sources:
            continue
        if not _is_prompt_text(t):
            continue
        title = str((n.get("_meta") or {}).get("title", ""))
        if _looks_negative(f"{nid} {title}", t):
            add_neg(t)
        else:
            add_pos(t)

    return {"positive": positives, "negative": negatives}


def _resolve_text(val, graph: dict, depth: int = 0) -> str:
    """把 conditioning / text 引脚解析为最终文本（沿链路回溯）。"""
    if depth > 32:
        return ""
    if isinstance(val, str):
        return val.strip()
    if not (isinstance(val, list) and len(val) == 2 and isinstance(val[0], (str, int))):
        return ""
    node = graph.get(str(val[0]))
    if not isinstance(node, dict):
        return ""
    return _node_text(node, graph, depth, val[1])


def _node_text(node: dict, graph: dict, depth: int, slot: int = 0) -> str:
    """从一个节点取最终文本；穿越文本源/传递节点/开关节点。"""
    inputs = node.get("inputs", {})
    if not isinstance(inputs, dict):
        return ""
    cls = node.get("class_type", "")

    if cls in INDEX_SWITCH_INPUTS:
        index = inputs.get("index", 0)
        if isinstance(index, int):
            return _resolve_text(inputs.get(f"{INDEX_SWITCH_INPUTS[cls]}{index}"), graph, depth + 1)
        return ""

    # 文本联结节点：把 text1..text10 按 separator 拼成一条（只拼在用的）
    if cls in TEXT_MERGE_NODES:
        parts: list[str] = []
        for i in range(1, 11):
            v = inputs.get(f"text{i}")
            r = _resolve_text(v, graph, depth + 1) if isinstance(v, list) else (str(v).strip() if isinstance(v, str) else "")
            if r:
                parts.append(r)
        if not parts:
            return ""
        sep = inputs.get("separator")
        sep = sep if isinstance(sep, str) and sep else ", "
        return sep.join(parts)

    if cls in TEXT_SOURCE_NODES:
        if cls in DUAL_PROMPT_ENCODERS and slot == 1:
            return _resolve_text(inputs.get("negative_prompt"), graph, depth + 1)
        if cls in {"CLIPTextEncodeSDXL", "CLIPTextEncodeFlux"}:
            parts = (
                _resolve_text(inputs.get(key), graph, depth + 1)
                for key in ("text_g", "text_l", "clip_l", "t5xxl")
            )
            return _join(list(dict.fromkeys(filter(None, parts))))
        for key in ("text", "prompt", "string", "string_value", "text_value", "Constant"):
            text = _resolve_text(inputs.get(key), graph, depth + 1)
            if text:
                return text
        if cls not in PASSTHROUGH_NODES:
            return ""

    if cls in CONDITIONING_INPUTS:
        keys = CONDITIONING_INPUTS[cls]
        if cls == "ControlNetApplyAdvanced":
            keys = (keys[1] if slot == 1 else keys[0],)
        parts = (_resolve_text(inputs.get(key), graph, depth + 1) for key in keys)
        return _join(list(dict.fromkeys(filter(None, parts))))

    # 仅传递/开关节点沿输入引脚回溯；其余节点（如 ConditioningZeroOut、ControlNet
    # 应用）不穿透，避免负向链路误取正向文本
    if cls not in PASSTHROUGH_NODES:
        return ""
    for name, v in inputs.items():
        if isinstance(v, list) and v and isinstance(v[0], str):
            r = _resolve_text(v, graph, depth + 1)
            if r:
                return r
    return ""


# UI 图中真正承载提示词文本的节点类型（兜底启发式用；连接回溯优先于 widget 值）
UI_TEXT_NODES = {
    "CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeControlNet",
    "CR Text",
    "JjkText",
    "easy showAnything", "ShowText|pysssss", "AnimaStyleExplorer", "CLIPTextEncodeFlux",
} | PROMPT_ENCODERS


def _ui_link_sources(graph: dict) -> dict[str, tuple[str, int]]:
    sources = {}
    for link in graph.get("links") or []:
        if isinstance(link, list) and len(link) >= 3:
            sources[str(link[0])] = (str(link[1]), link[2])
        elif isinstance(link, dict) and "id" in link and "origin_id" in link:
            sources[str(link["id"])] = (str(link["origin_id"]), link.get("origin_slot", 0))
    return sources


def _num_suffix(name: str) -> int:
    """提取 text1/text2/... 的数字后缀用于排序；无后缀则按序返回大数保持分布。"""
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    return int(digits) if digits else 10 ** 6


def _ui_widget_texts(node: dict) -> list[str]:
    """取 UI 节点的提示词候选：widgets_values 首项为字符串或字符串数组。"""
    wv = node.get("widgets_values")
    if not isinstance(wv, list) or not wv:
        return []
    first = wv[0]
    if isinstance(first, str):
        return [first.strip()]
    if isinstance(first, list):
        return [str(x).strip() for x in first if isinstance(x, str) and x.strip()]
    return []


def _extract_prompt_lists_ui(graph: dict) -> dict:
    """UI workflow 图（nodes/links）提取提示词列表（去重保序 + 长度过滤 + 启发式正负）。

    - 主路径：从采样器/引导器的 positive/negative 连线，沿 conditioning 源节点再经
      text 输入连线回溯 STRING 源（穿越 Any Switch / easy getNode 等），取真实生效的提示词；
    - 兜底：未命中的 CLIPTextEncode / CR Text / easy showAnything 等文本节点的 widget 值
      （含数组），启发式判定正负。
    """
    positives: list[str] = []
    negatives: list[str] = []
    pos_seen = set()
    neg_seen = set()

    def add_pos(t: str):
        t = (t or "").strip()
        if t and t not in pos_seen:
            pos_seen.add(t)
            positives.append(t)

    def add_neg(t: str):
        t = (t or "").strip()
        if t and t not in neg_seen:
            neg_seen.add(t)
            negatives.append(t)

    nodes = graph.get("nodes") or []
    link_from = _ui_link_sources(graph)
    by_id: dict = {}
    for n in nodes:
        if isinstance(n, dict):
            by_id[str(n.get("id", ""))] = n

    # 1) 主路径：采样器 / 引导器的正负 conditioning 链路回溯
    for n in nodes:
        if not isinstance(n, dict) or n.get("mode") in (2, 4):
            continue
        ntype = _cls(n)
        if not ntype.startswith("KSampler") and ntype not in SAMPLER_POS_NEG | GUIDER_NODES:
            continue
        for key in ("positive", "conditioning", "cond1", "cond2"):
            add_pos(_ui_trace_text(n, key, by_id, link_from))
        add_neg(_ui_trace_text(n, "negative", by_id, link_from))

    # 文本联结节点（UI）：其 text* 输入源作为「已并入拼接结果」，兜底不再单独收集。
    merge_child_ids: set[str] = set()
    for n in nodes:
        if not isinstance(n, dict) or n.get("type", "") not in TEXT_MERGE_NODES:
            continue
        for inp in n.get("inputs") or []:
            if not isinstance(inp, dict) or inp.get("link") is None:
                continue
            source = link_from.get(str(inp["link"]))
            if source:
                merge_child_ids.add(source[0])

    # 2) 兜底：未命中的文本节点（widget 值，含数组），启发式正负
    ordered = sorted(
        (n for n in nodes if isinstance(n, dict) and n.get("type", "") in UI_TEXT_NODES),
        key=lambda n: int(n["id"]) if str(n.get("id", "")).isdigit() else 0,
    )
    for n in ordered:
        if n.get("mode") in (2, 4) or str(n.get("id", 0) or 0) in merge_child_ids:
            continue
        for t in _ui_widget_texts(n):
            if not _is_prompt_text(t) or t in pos_seen or t in neg_seen:
                continue
            if _looks_negative(str(n.get("title") or n.get("id", "")), t):
                add_neg(t)
            else:
                add_pos(t)

    return {"positive": positives, "negative": negatives}


def _ui_trace_text(node: dict, input_name: str, by_id: dict, link_from: dict, depth: int = 0) -> str:
    """从 UI 节点的某输入连线回溯文本源（返回首个有效提示词文本）。"""
    if depth > 14:
        return ""
    for inp in node.get("inputs") or []:
        if not isinstance(inp, dict):
            continue
        if inp.get("name") != input_name or inp.get("link") is None:
            continue
        source = link_from.get(str(inp["link"]))
        if source is None:
            return ""
        return _ui_node_text(by_id.get(source[0]), by_id, link_from, depth, source[1])
    return ""


def _ui_node_text(node, by_id: dict, link_from: dict, depth: int = 0, slot: int = 0) -> str:
    """UI 图节点文本：文本源优先 text 输入连线，其次 widget 值；传递节点沿首个可解析输入回溯。"""
    if not node or depth > 32 or node.get("mode") == 2:
        return ""
    ntype = node.get("type", "")
    inputs = node.get("inputs") or []

    if ntype in INDEX_SWITCH_INPUTS:
        widgets = node.get("widgets_values")
        if any(isinstance(pin, dict) and pin.get("name") == "index" and pin.get("link") is not None for pin in inputs):
            return ""
        index = widgets[0] if isinstance(widgets, list) and widgets else 0
        if isinstance(index, int):
            return _ui_trace_text(node, f"{INDEX_SWITCH_INPUTS[ntype]}{index}", by_id, link_from, depth + 1)
        return ""

    # 文本联结节点：沿各 text* 输入连线回溯源文本，按 widgets_values[0] 作 separator 拼接。
    # 某输入源节点 mode==4（bypass）或自身 mode==4 时跳过该输入。
    if ntype in TEXT_MERGE_NODES:
        if node.get("mode") == 4:
            return ""
        parts: list[str] = []
        # 按输入名排序保证顺序：text1, text2, ...（含可能缺失的中间号）
        merged = {}
        for inp in inputs:
            if not isinstance(inp, dict) or inp.get("link") is None:
                continue
            name = str(inp.get("name") or "")
            if not name.startswith("text"):
                continue
            source = link_from.get(str(inp["link"]))
            if source is None:
                continue
            src = by_id.get(source[0])
            # 输入源节点 bypass（mode==4）视为不使用
            if isinstance(src, dict) and src.get("mode") == 4:
                continue
            r = _ui_node_text(src, by_id, link_from, depth + 1, source[1])
            if r:
                merged[name] = r
        # text1 < text2 < ... 排序
        for name in sorted(merged, key=lambda k: _num_suffix(k)):
            parts.append(merged[name])
        if not parts:
            return ""
        wv = node.get("widgets_values")
        sep = ", "
        if isinstance(wv, list) and wv and isinstance(wv[0], str) and wv[0]:
            sep = wv[0]
        return sep.join(parts)

    # 文本源节点：若 text 输入被连线接管（如 CR Text → Any Switch → CLIPTextEncode.text），
    # 沿连线取真正生效的文本；否则取 widget 值
    if ntype in UI_TEXT_NODES | TEXT_SOURCE_NODES and node.get("mode") != 4:
        if ntype in DUAL_PROMPT_ENCODERS and slot == 1:
            if ntype == "Easy_QwenEdit2509":
                return ""
            return (
                _ui_trace_text(node, "negative_prompt", by_id, link_from, depth + 1)
                or _widget_val(node, 1).strip()
            )
        for key in ("text", "prompt", "string", "text_value"):
            text = _ui_trace_text(node, key, by_id, link_from, depth + 1)
            if text:
                return text
        for t in _ui_widget_texts(node):
            if t:
                return t
        return ""

    if ntype in CONDITIONING_INPUTS:
        keys = CONDITIONING_INPUTS[ntype]
        if ntype == "ControlNetApplyAdvanced":
            keys = (keys[1] if slot == 1 else keys[0],)
        parts = (_ui_trace_text(node, key, by_id, link_from, depth + 1) for key in keys)
        return _join(list(dict.fromkeys(filter(None, parts))))

    # 传递 / 开关节点（Any Switch、easy getNode 等）沿输入回溯；其余节点（如
    # ConditioningZeroOut、ControlNet 应用）不穿透，避免负向链路误取正向文本
    if ntype not in PASSTHROUGH_NODES:
        return ""
    for inp in inputs:
        if not isinstance(inp, dict) or inp.get("link") is None:
            continue
        source = link_from.get(str(inp["link"]))
        if source is None:
            continue
        r = _ui_node_text(by_id.get(source[0]), by_id, link_from, depth + 1, source[1])
        if r:
            return r
    return ""


def _looks_negative(node_id: str, text: str) -> bool:
    """启发式判断该节点/文本更可能承载负向提示词。"""
    low = (node_id or "").lower()
    if "negative" in low:
        return True
    markers = (
        "lowres", "worst", "extra fingers", "extra legs", "missing fingers",
        "bad anatomy", "bad hands", "blurry", "jpeg artifacts", "watermark",
        "poorly drawn", "deformed", "out of frame", "artifacts",
        "mosaic", "censored",
        # 中文负面词：原中文负向提示词若无负面标记会被误判为正向，污染 prompt
        "马赛克", "低分辨率", "模糊", "扭曲", "噪点", "水印", "乱码",
        "崩坏", "畸形", "多余的手指", "多余的腿", "手指错乱", "肢体错乱",
        "画质差", "分辨率低", "瑕疵", "重影", "过曝", "欠曝",
    )
    return any(m in (text or "").lower() for m in markers)


def _join(bucket: list[str]) -> str:
    return "\n".join(x for x in bucket if x and x.strip())


def _model_input(node: dict) -> str:
    """取主模型加载节点的模型名输入键值（兼容各加载器命名；UI 图 inputs 为数组）。"""
    inputs = node.get("inputs", {})
    if not isinstance(inputs, dict):
        return ""
    for key in ("ckpt_name", "unet_name", "model_name", "loader_name"):
        val = inputs.get(key)
        if val:
            return str(val)
    return ""


def _widget_val(node: dict, idx: int) -> str:
    wv = node.get("widgets_values")
    if isinstance(wv, list) and idx < len(wv):
        v = wv[idx]
        if isinstance(v, str):
            return v
    return ""


def _cls(node: dict) -> str:
    return str(node.get("class_type", "") or node.get("type", ""))


def _input_source(node: dict, key: str, is_ui: bool, link_from: Optional[dict]) -> str:
    if is_ui:
        for inp in node.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("name") == key:
                lid = inp.get("link")
                if lid is not None and link_from:
                    return link_from.get(str(lid), ("", 0))[0]
        return ""
    pin = node.get("inputs", {}).get(key)
    if isinstance(pin, list) and len(pin) == 2 and isinstance(pin[0], (str, int)):
        return str(pin[0])
    return ""


def _trace_model(sampler: dict, is_ui: bool, id_map: dict, link_from: Optional[dict]) -> str:
    """沿 model 输入链回溯到主模型加载器节点。"""
    cur = _input_source(sampler, "model", is_ui, link_from) or _input_source(sampler, "guider", is_ui, link_from)
    seen = set()
    while cur and cur not in seen:
        seen.add(cur)
        node = id_map.get(cur)
        if not node:
            break
        if _cls(node) in MAIN_MODEL_LOADERS:
            return _model_input(node) or _widget_val(node, 0)
        key = "model"
        if not is_ui and _cls(node) == "ComfySwitchNode":
            switch = node["inputs"].get("switch")
            if isinstance(switch, bool):
                key = "on_true" if switch else "on_false"
        cur = _input_source(node, key, is_ui, link_from)
    return ""


def _manager_loras(node_id, is_ui, graph, link_from, visited):
    node = graph.get(node_id)
    if not node or node_id in visited or (is_ui and node.get("mode") in (2, 4)):
        return
    visited.add(node_id)
    if is_ui:
        input_names = [pin.get("name", "") for pin in node.get("inputs", []) if isinstance(pin, dict)]

        def resolve_text(key):
            return _ui_trace_text(node, key, graph, link_from)
    else:
        input_names = node["inputs"]

        def resolve_text(key):
            return _resolve_text(node["inputs"].get(key), graph)

    for key in input_names:
        if key.startswith("lora_stack"):
            source = _input_source(node, key, is_ui, link_from)
            if _cls(graph.get(source, {})) in lora_manager.STACKERS:
                yield from _manager_loras(source, is_ui, graph, link_from, visited)
    yield from lora_manager.entries(node, is_ui, resolve_text)


def _strength_used(strength) -> bool:
    """权重≠0 才算「在用」（负权重如 -2.0 也算在用）。"""
    s = _to_float(strength)
    return s is not None and s != 0.0


def _num_loras(node: dict, is_ui: bool) -> int:
    """easy loraStack 的生效槽位上限 num_loras；缺失/非整数时保守回退 10 槽。"""
    if is_ui:
        return 10  # UI 图无显式 num_loras widget 时可遍历全部
    raw = node.get("inputs", {}).get("num_loras")
    n = _to_int(raw)
    return n if n is not None and n >= 0 else 10


def _extract_easy_lora_stack(node: dict, is_ui: bool) -> list[tuple[str, float]]:
    """从 easy loraStack / easy loraStackApply 提取在用 LoRA 及权重。

    UI 格式：``widgets_values`` 每 4 项一组 [name, strength, ...]，逐组遍历，``num_loras``
    缺失时遍历全部槽位；API 格式：``lora_i_name`` / ``lora_i_strength``（i 从 1 起）直列。
    以 num_loras 为上限取前 N 槽（超出部分即使 name/strength 非空的「历史残留」也不生效）；
    整堆 ``toggle=False`` 则跳过；单槽 strength==0 排除、负权重仍算在用。
    """
    out: list[tuple[str, float]] = []

    if is_ui:
        wv = node.get("widgets_values")
        if isinstance(wv, list) and len(wv) >= 4:
            group = 4
            for i in range(0, len(wv) - (len(wv) % group), group):
                name = wv[i]
                strength = wv[i + 1]
                if isinstance(name, str) and name.strip() and _strength_used(strength):
                    out.append((name.strip(), round(_to_float(strength) or 0.0, 4)))
        return out

    # API：直列 lora_i_name / lora_i_strength
    inputs = node.get("inputs", {}) or {}
    limit = _num_loras(node, is_ui)
    seen = set()
    slot = 0
    for i in range(1, 1000):
        name_key = f"lora_{i}_name"
        if name_key not in inputs:
            name_key = f"lora{i}_name"
            if name_key not in inputs:
                break
        # num_loras 限制的是「参与堆叠的槽位数量」：超出上限的槽位即使有残留数据也不生效
        if limit and slot >= limit:
            break
        slot += 1
        strength_key = name_key.replace("name", "strength")
        name = inputs.get(name_key)
        strength = inputs.get(strength_key)
        if not (isinstance(name, str) and name.strip()):
            continue
        if not _strength_used(strength):
            continue
        if name.strip() in seen:
            continue
        seen.add(name.strip())
        out.append((name.strip(), round(_to_float(strength) or 0.0, 4)))
    return out


def extract_assets(graph: dict) -> dict:
    """提取主模型 / LoRA / VAE 名称。

    兼容两种 ComfyUI 构图格式：
    - UI workflow 图：``{"nodes": [...], "links": [...]}``，连线在 links 数组；
    - API prompt 图：``{node_id: {"class_type", "inputs"}}``，连线在内联 pin。

    主模型优先取「连通到主采样器 model 输入的加载器」，从而在多阶段
    （文生图→细节增强→超分）工作流里精准命中真正的主渲染模型；
    LoRA 采集工作流内全部 LoRA 变种。
    """
    is_ui = isinstance(graph, dict) and isinstance(graph.get("nodes"), list)
    if is_ui:
        pairs = [
            (str(n.get("id", "")), n)
            for n in graph["nodes"]
            if isinstance(n, dict)
        ]
        link_from: Optional[dict] = _ui_link_sources(graph)
    else:
        pairs = list(graph.items())
        link_from = None
    id_map = {nid: n for nid, n in pairs}

    loader_names: list[str] = []
    loras: list[str] = []
    lora_weights: list[tuple[str, float]] = []
    lora_clip_weights: dict[str, float] = {}
    vae = ""

    for _nid, n in pairs:
        if is_ui and n.get("mode") in (2, 4):
            continue
        cls = _cls(n)
        if cls in MAIN_MODEL_LOADERS:
            name = _model_input(n) or _widget_val(n, 0)
            if name:
                loader_names.append(str(name))
        elif cls in LORA_LOADERS:
            lora = n.get("inputs", {}).get("lora_name") if not is_ui else None
            lora = lora or _widget_val(n, 0)
            if lora:
                lora = str(lora)
                loras.append(lora)
                # 标准 LoraLoader：权重看 strength_model（UI widgets_values[？] / API inputs.strength_model）
                strength = _to_float(n.get("inputs", {}).get("strength_model")) if not is_ui else None
                if strength is None and not is_ui:
                    strength = _to_float(n.get("inputs", {}).get("strength"))
                lora_weights.append((lora, round(strength or 0.0, 4)))
        elif cls in lora_manager.LOADERS:
            for name, model_weight, clip_weight in _manager_loras(_nid, is_ui, id_map, link_from, set()):
                if name not in loras:
                    loras.append(name)
                    lora_weights.append((name, model_weight))
                    lora_clip_weights[name] = clip_weight
        elif cls in EASY_LORA_STACKS:
            for name, strength in _extract_easy_lora_stack(n, is_ui):
                loras.append(name)
                lora_weights.append((name, strength))
        elif cls == "VAELoader":
            val = _widget_val(n, 0)
            if not val and not is_ui:
                val = str(n.get("inputs", {}).get("vae_name") or "")
            vae = val or vae

    # 主模型：优先走主采样器链路；找不到再回退首个加载器
    model = ""
    for prefix in ("KSampler", "SamplerCustom"):
        if model:
            break
        for _nid, n in pairs:
            if _cls(n).startswith(prefix):
                model = _trace_model(n, is_ui, id_map, link_from)
                if model:
                    break
    if not model and loader_names:
        model = loader_names[0]

    # 名称去重保序；lora_weights 与 loras 同名同序（同步去重）
    seen = set()
    dedup_loras: list[str] = []
    dedup_weights: list[tuple[str, float]] = []
    for name, w in zip(loras, lora_weights):
        if name in seen:
            continue
        seen.add(name)
        dedup_loras.append(name)
        dedup_weights.append(w)

    return {
        "model_name": model,
        "loras": dedup_loras,
        "lora_weights": dedup_weights,
        "lora_clip_weights": lora_clip_weights,
        "vae": vae,
    }


def extract_sampler_params(graph: dict) -> dict:
    """提取采样参数。seed 支持三种形式：字面量、`noise_seed` 键（KSamplerAdvanced）、
    引脚引用 `[node_id, 0]`（回溯到源节点取字面 seed 值）。"""
    for n in _collect_ksamplers(graph):
        i = n.get("inputs", {})
        seed = _resolve_seed(i, graph)
        return {
            "seed": seed,
            "steps": _to_int(i.get("steps")),
            "cfg": _to_float(i.get("cfg")),
            "sampler": str(i.get("sampler_name") or ""),
            "scheduler": str(i.get("scheduler") or ""),
            "denoise": _to_float(i.get("denoise")),
        }
    return {}


def _resolve_seed(inputs: dict, graph: dict, depth: int = 0) -> Optional[int]:
    """解析 seed：字面量 / `noise_seed` / 引脚引用。

    - KSamplerAdvanced 用 ``noise_seed`` 而非 ``seed``；
    - seed 值可能为 ``[node_id, output_index]`` 引脚，指向 ``Seed (rgthree)`` 等源节点，
      此时沿 link 回溯取源节点字面 seed 值（最多回溯 5 层防环）。
    """
    if depth > 5:
        return None
    raw = inputs.get("seed")
    if raw is None:
        raw = inputs.get("noise_seed")
    if _to_int(raw) is not None:
        return _to_int(raw)
    # 引脚引用：回溯源节点取 seed
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        node = graph.get(raw[0])
        if isinstance(node, dict):
            src_inputs = node.get("inputs", {})
            # 优先源节点自身 inputs，其次转成带 link 的引用来回溯（Seed (rgthree) 链）
            if isinstance(src_inputs, dict):
                val = src_inputs.get("seed")
                if val is None:
                    # Seed (rgthree) 的 value 常存于 widgets_values 或 inputs.seed
                    val = src_inputs.get("value")
                if val is not None and _to_int(val) is not None:
                    return _to_int(val)
                return _resolve_seed(src_inputs, graph, depth + 1)
    return None


def _to_int(v: Any) -> Optional[int]:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _to_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_bytes(data: bytes, *, sidecar: Path | None = None) -> ParseResult:
    """Read embedded workflow metadata and fall back to a sibling text file."""
    result = ParseResult()
    try:
        with Image.open(io.BytesIO(data)) as img:
            result.width, result.height = img.size
            chunks = read_container_metadata(img)
    except Exception as exc:  # noqa: BLE001
        result.error = f"open image failed: {exc}"
        return result

    workflow = _load_json(chunks.get("workflow", ""))
    raw_prompt = chunks.get("prompt", "")
    prompt_graph = _load_json(raw_prompt)
    result.workflow = workflow if isinstance(workflow, dict) else None
    if isinstance(prompt_graph, dict):
        nodes = {
            str(key): node for key, node in prompt_graph.items()
            if isinstance(node, dict) and isinstance(node.get("class_type"), str)
            and isinstance(node.get("inputs"), dict)
        }
        result.prompt_graph = nodes or None

    if result.prompt_graph:
        plist = extract_prompt_lists(result.prompt_graph)
        result.positive_prompts = plist["positive"]
        result.negative_prompts = plist["negative"]
        result.__dict__.update(extract_assets(result.prompt_graph))
        result.__dict__.update(extract_sampler_params(result.prompt_graph))

    if result.workflow and isinstance(result.workflow.get("nodes"), list):
        if not result.prompt_graph:
            result.__dict__.update(extract_assets(result.workflow))
        if not result.positive_prompts or not result.negative_prompts:
            plist = extract_prompt_lists(result.workflow)
            result.positive_prompts = result.positive_prompts or plist["positive"]
            result.negative_prompts = result.negative_prompts or plist["negative"]

    embedded_text = chunks.get("parameters", "")
    if not embedded_text and prompt_graph is None and isinstance(raw_prompt, str):
        if not raw_prompt.lstrip().startswith(("{", "[")):
            embedded_text = raw_prompt
    positive, negative = split_prompt_text(embedded_text if isinstance(embedded_text, str) else "")
    positive = str(chunks.get("positive_prompt") or positive).strip()
    negative = str(chunks.get("negative_prompt") or negative).strip()
    if not (result.positive_prompts or positive) and sidecar is not None:
        try:
            positive, sidecar_negative = split_prompt_text(read_sidecar(sidecar))
            negative = negative or sidecar_negative
        except UnicodeError:
            pass
    if not result.positive_prompts and positive:
        result.positive_prompts = [positive]
    if not result.negative_prompts and negative:
        result.negative_prompts = [negative]
    result.prompt = _join(result.positive_prompts)
    result.negative_prompt = _join(result.negative_prompts)
    if not (result.workflow or result.prompt_graph or result.prompt or result.negative_prompt):
        result.error = "no comfyui meta found"
    return result
