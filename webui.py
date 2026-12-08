import html
import json
import os
import sys
import threading
import time

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
import atexit
import bisect
import glob
import hashlib
import io
import itertools
import posixpath
import queue
import re
import secrets
import shutil
import subprocess
import traceback
from multiprocessing.connection import Listener
from urllib.parse import unquote
import soundfile as sf

try:
    import pypdf
except ImportError:
    print("pypdf not installed. Run 'pip install pypdf' to enable PDF file support.")
    pypdf = None

try:
    import ebooklib
    from ebooklib import epub
    from bs4 import BeautifulSoup
except ImportError:
    print("EbookLib or BeautifulSoup not installed. Run 'pip install EbookLib beautifulsoup4 lxml' to enable EPUB file support.")
    ebooklib = None
    BeautifulSoup = None

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, "indextts"))

import argparse
parser = argparse.ArgumentParser(
    description="IndexTTS WebUI",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--verbose", action="store_true", default=False, help="Enable verbose mode")
parser.add_argument("--port", type=int, default=7860, help="Port to run the web UI on")
parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the web UI on")
parser.add_argument("--model_dir", type=str, default="./checkpoints", help="Model checkpoints directory")
parser.add_argument("--version", type=str, default="2.5", choices=["2", "2.5"], help="Model version to use")
parser.add_argument("--fp16", action="store_true", default=False, help="Use FP16 for inference if available")
parser.add_argument("--deepspeed", action="store_true", default=False, help="Use DeepSpeed to accelerate if available")
parser.add_argument("--cuda_kernel", action="store_true", default=False, help="Use CUDA kernel for inference if available")
parser.add_argument("--accel", action="store_true", default=False, help="Use GPT2 acceleration engine if available")
parser.add_argument("--torch_compile", action="store_true", default=False, help="Use torch.compile to optimize s2mel if available")
parser.add_argument("--qwen_emo", action="store_true", default=False, help="Load QwenEmotion even on a low-VRAM GPU, where it is skipped by default")
parser.add_argument("--gui_seg_tokens", type=int, default=120, help="GUI: Max tokens per generation segment")
parser.add_argument("--share", action="store_true", default=False, help="Enable the sharing mode of Gradio WebUI for easier use on platforms such as Colab.")

cmd_args = parser.parse_args()

# Validate optional acceleration dependencies early, so missing extras fail
# at startup instead of halfway through inference.
def _require_optional_extra(flag_name, module_name, install_cmd):
    try:
        __import__(module_name)
    except ImportError:
        parser.error(
            f"--{flag_name} requires {module_name}, which is not installed. "
            f"Install it with: {install_cmd}"
        )

if cmd_args.accel:
    _require_optional_extra("accel", "flash_attn", "uv sync --extra accel")

if cmd_args.torch_compile:
    _require_optional_extra("torch_compile", "triton", "uv sync --extra torch_compile")

REQUIRED_FILES = {
    "2": ["bpe.model", "gpt.pth", "s2mel.pth", "wav2vec2bert_stats.pt"],
    "2.5": [
        "gpt.pth",
        "s2mel.pth",
        "codec.pth",
        "multilingual_zh_ja_yue_char_del.tiktoken",
        "wav2vec2bert_stats.pt",
    ],
}
MODEL_REPO = {
    "2": "IndexTeam/IndexTTS-2",
    "2.5": "IndexTeam/IndexTTS-2.5",
}
required_files = REQUIRED_FILES[cmd_args.version]
missing = [f for f in required_files if not os.path.exists(os.path.join(cmd_args.model_dir, f))]
if missing:
    print(
        f"Model directory {cmd_args.model_dir} is incomplete for v{cmd_args.version} "
        f"(missing: {', '.join(missing)}). Downloading {MODEL_REPO[cmd_args.version]}..."
    )
    from indextts.utils.model_download import snapshot_download
    try:
        snapshot_download(MODEL_REPO[cmd_args.version], local_dir=cmd_args.model_dir)
    except Exception as e:
        print(f"Failed to download model to {cmd_args.model_dir}: {e}")
        sys.exit(1)
    missing = [f for f in required_files if not os.path.exists(os.path.join(cmd_args.model_dir, f))]
    if missing:
        print(f"Failed to download model to {cmd_args.model_dir} (still missing: {', '.join(missing)}). Please download it manually.")
        sys.exit(1)
    print("Model downloaded successfully.")

from indextts.utils.model_download import ensure_config_available
try:
    ensure_config_available(cmd_args.model_dir, version=cmd_args.version)
except Exception as e:
    print(f"Failed to download config.yaml: {e}")
    sys.exit(1)

IS_V25 = cmd_args.version == "2.5"

import gradio as gr
from indextts.utils.examples_downloader import ensure_examples_available
from indextts.utils.presets import list_presets, save_preset, load_preset, delete_preset
from tools.i18n.i18n import I18nAuto

if IS_V25:
    from indextts.infer_v2_5 import IndexTTS2
else:
    from indextts.infer_v2 import IndexTTS2

i18n = I18nAuto(language="Auto")
MODE = 'local'

# Download example audio files if missing
ensure_examples_available()

LOW_VRAM_THRESHOLD_GB = 10.0


def detect_vram_gb():
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)


_vram_gb = detect_vram_gb()
LOW_VRAM = _vram_gb is not None and _vram_gb < LOW_VRAM_THRESHOLD_GB

HALF_PRECISION = cmd_args.fp16 or LOW_VRAM
LOAD_QWEN_EMO = cmd_args.qwen_emo or not LOW_VRAM

if LOW_VRAM:
    print(
        f">> {_vram_gb:.1f} GB VRAM detected (< {LOW_VRAM_THRESHOLD_GB:.0f} GB): "
        "enabling half precision"
        + ("" if LOAD_QWEN_EMO else " and skipping QwenEmotion")
    )
    if not LOAD_QWEN_EMO:
        print(">> Emotion control from a text description is unavailable; pass --qwen_emo to force it.")


def build_tts(use_accel=False, use_torch_compile=False):
    """Build an IndexTTS2 instance with the requested acceleration options."""
    import torch

    kwargs = dict(
        model_dir=cmd_args.model_dir,
        cfg_path=os.path.join(cmd_args.model_dir, "config.yaml"),
        use_deepspeed=cmd_args.deepspeed,
        use_cuda_kernel=cmd_args.cuda_kernel,
        use_accel=use_accel,
        use_torch_compile=use_torch_compile,
        use_qwen_emo=LOAD_QWEN_EMO,
    )
    if IS_V25:
        use_bf16 = HALF_PRECISION and torch.cuda.is_bf16_supported()
        if HALF_PRECISION and not use_bf16:
            print(">> BF16 is not supported on this device, falling back to full precision.")
        kwargs["use_bf16"] = use_bf16
    else:
        kwargs["use_fp16"] = HALF_PRECISION
    return IndexTTS2(**kwargs)


tts = build_tts(use_accel=cmd_args.accel, use_torch_compile=cmd_args.torch_compile)
import torch
import torchaudio
# 支持的语言列表
LANGUAGES = {
    "中文": "zh_CN",
    "English": "en_US"
}
EMO_CHOICES_ALL = [i18n("与音色参考音频相同"),
                i18n("使用情感参考音频"),
                i18n("使用情感向量控制"),
                i18n("使用情感描述文本控制")]
EMO_CHOICES_OFFICIAL = EMO_CHOICES_ALL[:-1]  # skip experimental features
EMO_CHOICES_EXPERIMENTAL = EMO_CHOICES_ALL if LOAD_QWEN_EMO else EMO_CHOICES_OFFICIAL

TASKS_DIR = os.path.join("outputs", "tasks")
os.makedirs(TASKS_DIR, exist_ok=True)
os.makedirs("prompts",exist_ok=True)

MAX_LENGTH_TO_USE_SPEED = 70
example_cases = []
with open("examples/cases.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        example = json.loads(line)
        if example.get("emo_audio",None):
            emo_audio_path = os.path.join("examples",example["emo_audio"])
        else:
            emo_audio_path = None

        case = [os.path.join("examples", example.get("prompt_audio", "sample_prompt.wav")),
                              EMO_CHOICES_ALL[example.get("emo_mode",0)],
                              example.get("text"),
                             emo_audio_path,
                             example.get("emo_weight",1.0),
                             example.get("emo_text",""),
                             example.get("emo_vec_1",0),
                             example.get("emo_vec_2",0),
                             example.get("emo_vec_3",0),
                             example.get("emo_vec_4",0),
                             example.get("emo_vec_5",0),
                             example.get("emo_vec_6",0),
                             example.get("emo_vec_7",0),
                             example.get("emo_vec_8",0),
                             ]
        # v2.5 needs the language per-example so ja/es/ar demos auto-select it
        if IS_V25:
            case.append(example.get("lang", "ZH"))
        example_cases.append(case)

def get_example_cases(include_experimental = False):
    if include_experimental and LOAD_QWEN_EMO:
        return example_cases  # show every example

    # exclude emotion control mode 3 (emotion from text description)
    return [x for x in example_cases if x[1] != EMO_CHOICES_ALL[3]]

def format_glossary_markdown():
    """将词汇表转换为Markdown表格格式"""
    if IS_V25 or not hasattr(tts, 'normalizer') or not tts.normalizer.term_glossary:
        return i18n("暂无术语")

    lines = [f"| {i18n('术语')} | {i18n('中文读法')} | {i18n('英文读法')} |"]
    lines.append("|---|---|---|")

    for term, reading in tts.normalizer.term_glossary.items():
        zh = reading.get("zh", "") if isinstance(reading, dict) else reading
        en = reading.get("en", "") if isinstance(reading, dict) else reading
        lines.append(f"| {term} | {zh} | {en} |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Preset management
# ---------------------------------------------------------------------------

def _build_preset_data(
    emo_control_method,
    emo_weight,
    vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
    emo_text,
    emo_random,
    do_sample,
    top_p,
    top_k,
    temperature,
    length_penalty,
    num_beams,
    repetition_penalty,
    max_mel_tokens,
    max_text_tokens_per_segment,
):
    """Collect all non-audio UI values into a dictionary for preset storage."""
    return {
        "emo_control_method": int(emo_control_method) if emo_control_method is not None else 0,
        "emo_weight": float(emo_weight) if emo_weight is not None else 0.65,
        "emo_vector": [
            float(v) if v is not None else 0.0
            for v in [vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8]
        ],
        "emo_text": emo_text or "",
        "emo_random": bool(emo_random),
        "advanced_params": {
            "do_sample": bool(do_sample),
            "top_p": float(top_p) if top_p is not None else 0.8,
            "top_k": int(top_k) if top_k is not None else 30,
            "temperature": float(temperature) if temperature is not None else 0.8,
            "length_penalty": float(length_penalty) if length_penalty is not None else 0.0,
            "num_beams": int(num_beams) if num_beams is not None else 3,
            "repetition_penalty": float(repetition_penalty) if repetition_penalty is not None else 10.0,
            "max_mel_tokens": int(max_mel_tokens) if max_mel_tokens is not None else 1500,
            "max_text_tokens_per_segment": int(max_text_tokens_per_segment)
            if max_text_tokens_per_segment is not None else 120,
        },
    }


def on_preset_save(
    name,
    prompt_audio,
    emo_control_method,
    emo_ref_path,
    emo_weight,
    vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
    emo_text,
    emo_random,
    do_sample,
    top_p,
    top_k,
    temperature,
    length_penalty,
    num_beams,
    repetition_penalty,
    max_mel_tokens,
    max_text_tokens_per_segment,
):
    """Save the current UI state as a named preset."""
    name = name.strip() if name else ""
    if not name:
        gr.Warning(i18n("预设名称不能为空"))
        # Callers index this result (`confirm_save_preset_from_modal` reads
        # `result[0]`/`result[1]`), so EVERY path has to return two updates. A bare
        # `gr.update()` is gradio's "skip" sentinel -- a plain dict -- and indexing
        # it raises `KeyError: 0`.
        return gr.update(), gr.update()

    data = _build_preset_data(
        emo_control_method, emo_weight,
        vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
        emo_text, emo_random,
        do_sample, top_p, top_k, temperature,
        length_penalty, num_beams, repetition_penalty,
        max_mel_tokens, max_text_tokens_per_segment,
    )

    existed = name in list_presets()
    try:
        save_preset(name, data, prompt_audio=prompt_audio, emo_audio=emo_ref_path)
        msg = i18n("预设名称已存在，已覆盖") if existed else i18n("预设已保存")
        gr.Info(msg, duration=2)
    except Exception as e:
        gr.Error(f"{i18n('加载预设失败')}: {e}")
        return gr.update(), gr.update()

    choices = [""] + list_presets()
    has_presets = len(choices) > 1
    return (
        gr.update(choices=choices, value=name, interactive=has_presets),
        gr.update(choices=choices, value=name, interactive=has_presets),
    )


def on_preset_load(name):
    """Load a preset and return updates for all relevant UI components.

    The early-exit paths below return gradio's "skip" sentinel (a bare
    `gr.update()`), NOT `{}`. This handler drives multi-output events, and gradio
    wraps a lone non-tuple value into a one-element list, so an empty dict fails
    its output-arity check with "didn't return enough output values". The
    sentinel, by contrast, is expanded to skip every output.
    """
    if not name:
        return gr.update()

    data = load_preset(name)
    if data is None:
        gr.Warning(i18n("预设不存在"))
        return gr.update()

    try:
        emo_method = int(data.get("emo_control_method", 0))
        is_experimental = emo_method == 3

        # Resolve audio paths; warn if files are missing.
        prompt_path = data.get("prompt_audio", "") or None
        emo_path = data.get("emo_audio", "") or None
        missing = []
        if prompt_path and not os.path.exists(prompt_path):
            missing.append("prompt")
            prompt_path = None
        if emo_path and not os.path.exists(emo_path):
            missing.append("emotion")
            emo_path = None
        if missing:
            gr.Warning(i18n("参考音频文件缺失，已跳过"))

        emo_weight_value = data.get("emo_weight", 0.65)
        emo_vec = data.get("emo_vector", [0.0] * 8)
        emo_text_value = data.get("emo_text", "")
        emo_random_value = data.get("emo_random", False)
        advanced = data.get("advanced_params", {})

        # Ensure the emotion vector has 8 elements.
        if len(emo_vec) < 8:
            emo_vec = emo_vec + [0.0] * (8 - len(emo_vec))
        elif len(emo_vec) > 8:
            emo_vec = emo_vec[:8]

        # Update the radio choices when loading an experimental preset.
        emo_choices = EMO_CHOICES_EXPERIMENTAL if is_experimental else EMO_CHOICES_OFFICIAL
        if emo_method >= len(emo_choices):
            gr.Warning(i18n("该预设使用了情感描述文本控制，当前显存不足未加载该模型，已重置为默认方式"))
            emo_method = 0
            is_experimental = False
            emo_choices = EMO_CHOICES_OFFICIAL

        return {
            experimental_checkbox: gr.update(value=is_experimental),
            emo_control_method: gr.update(choices=emo_choices, value=emo_choices[emo_method]),
            prompt_audio: gr.update(value=prompt_path),
            emo_upload: gr.update(value=emo_path),
            emo_weight: gr.update(value=emo_weight_value),
            vec1: gr.update(value=emo_vec[0]),
            vec2: gr.update(value=emo_vec[1]),
            vec3: gr.update(value=emo_vec[2]),
            vec4: gr.update(value=emo_vec[3]),
            vec5: gr.update(value=emo_vec[4]),
            vec6: gr.update(value=emo_vec[5]),
            vec7: gr.update(value=emo_vec[6]),
            vec8: gr.update(value=emo_vec[7]),
            emo_text: gr.update(value=emo_text_value),
            emo_random: gr.update(value=emo_random_value),
            do_sample: gr.update(value=advanced.get("do_sample", True)),
            top_p: gr.update(value=advanced.get("top_p", 0.8)),
            top_k: gr.update(value=advanced.get("top_k", 30)),
            temperature: gr.update(value=advanced.get("temperature", 0.8)),
            length_penalty: gr.update(value=advanced.get("length_penalty", 0.0)),
            num_beams: gr.update(value=advanced.get("num_beams", 3)),
            repetition_penalty: gr.update(value=advanced.get("repetition_penalty", 10.0)),
            max_mel_tokens: gr.update(value=advanced.get("max_mel_tokens", 1500)),
            max_text_tokens_per_segment: gr.update(
                value=advanced.get("max_text_tokens_per_segment", 120)
            ),
        }
    except Exception as e:
        gr.Error(f"{i18n('加载预设失败')}: {e}")
        return gr.update()


def on_preset_delete(name):
    """Delete the selected preset and refresh the dropdown."""
    if not name:
        gr.Warning(i18n("请选择预设"))
        return gr.update()

    if delete_preset(name):
        gr.Info(i18n("预设已删除"), duration=2)
    else:
        gr.Warning(i18n("预设不存在"))

    choices = [""] + list_presets()
    has_presets = len(choices) > 1
    return (
        gr.update(value="", choices=choices, interactive=has_presets),
        gr.update(value="", choices=choices, interactive=has_presets),
    )


def update_save_preset_button(prompt_audio):
    """Enable the save button only when a voice reference audio is uploaded."""
    return gr.update(interactive=bool(prompt_audio))


def update_delete_preset_button(preset_name):
    """Enable the delete button only when a preset is selected."""
    return gr.update(interactive=bool(preset_name))


def format_preset_details(name):
    """Render a preset's parameters as a Markdown table for the management tab."""
    if not name:
        return i18n("请选择要管理的预设")

    data = load_preset(name)
    if data is None:
        return i18n("预设不存在")

    try:
        emo_method = int(data.get("emo_control_method", 0))
        emo_label = EMO_CHOICES_ALL[emo_method] if 0 <= emo_method < len(EMO_CHOICES_ALL) else i18n("未知")
        emo_weight = data.get("emo_weight", 0.0)
        emo_vec = data.get("emo_vector", [0.0] * 8)
        emo_text = data.get("emo_text", "") or i18n("无")
        emo_random = data.get("emo_random", False)
        advanced = data.get("advanced_params", {})
        prompt_path = data.get("prompt_audio", "") or i18n("无")
        emo_path = data.get("emo_audio", "") or i18n("无")

        lines = [
            f"### {i18n('预设详情')}: {name}",
            "",
            f"| {i18n('属性')} | {i18n('值')} |",
            "|---|---|",
            f"| {i18n('名称')} | {name} |",
            f"| {i18n('情感控制方式')} | {emo_label} |",
            f"| {i18n('情感权重')} | {emo_weight} |",
            f"| {i18n('情感随机采样')} | {'On' if emo_random else 'Off'} |",
            f"| {i18n('音色音频')} | `{prompt_path}` |",
            f"| {i18n('情感音频')} | `{emo_path}` |",
            "",
            f"**{i18n('情感向量')}**: `[{', '.join(str(round(v, 2)) for v in emo_vec)}]`",
            "",
            f"**{i18n('情感描述文本')}**: {emo_text}",
            "",
            f"**{i18n('高级生成参数设置')}**:",
            "",
        ]
        for key, value in advanced.items():
            lines.append(f"- `{key}`: {value}")
        return "\n".join(lines)
    except Exception as e:
        return f"{i18n('加载预设失败')}: {e}"


def refresh_preset_choices():
    """Return fresh choices and interactive state for all preset dropdowns."""
    choices = [""] + list_presets()
    has_presets = len(choices) > 1
    return (
        gr.update(choices=choices, value="", interactive=has_presets),
        gr.update(choices=choices, value="", interactive=has_presets),
    )


def _format_preset_preview(
    prompt_audio,
    emo_control_method,
    emo_ref_path,
    emo_weight,
    vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
    emo_text,
    emo_random,
    do_sample,
    top_p,
    top_k,
    temperature,
    length_penalty,
    num_beams,
    repetition_penalty,
    max_mel_tokens,
    max_text_tokens_per_segment,
):
    """Format the current UI state as a Markdown preview for the save modal."""
    emo_label = EMO_CHOICES_ALL[emo_control_method] if 0 <= emo_control_method < len(EMO_CHOICES_ALL) else i18n("未知")
    vec = [float(v) for v in [vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8]]
    prompt_label = os.path.basename(prompt_audio) if prompt_audio else i18n("无")
    emo_label_audio = os.path.basename(emo_ref_path) if emo_ref_path else i18n("无")

    lines = [
        f"**{i18n('情感控制方式')}**: {emo_label}",
        f"**{i18n('情感权重')}**: {emo_weight}",
        f"**{i18n('情感随机采样')}**: {'On' if emo_random else 'Off'}",
        f"**{i18n('音色音频')}**: `{prompt_label}`",
        f"**{i18n('情感音频')}**: `{emo_label_audio}`",
        "",
        f"**{i18n('情感向量')}**: `[{', '.join(str(round(v, 2)) for v in vec)}]`",
        f"**{i18n('情感描述文本')}**: {emo_text or i18n('无')}",
        "",
        f"**{i18n('高级生成参数设置')}**:",
        f"- do_sample: {do_sample}",
        f"- top_p: {top_p}",
        f"- top_k: {top_k}",
        f"- temperature: {temperature}",
        f"- length_penalty: {length_penalty}",
        f"- num_beams: {num_beams}",
        f"- repetition_penalty: {repetition_penalty}",
        f"- max_mel_tokens: {max_mel_tokens}",
        f"- max_text_tokens_per_segment: {max_text_tokens_per_segment}",
    ]
    return "\n".join(lines)


def open_save_preset_modal(
    prompt_audio,
    emo_control_method,
    emo_ref_path,
    emo_weight,
    vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
    emo_text,
    emo_random,
    do_sample,
    top_p,
    top_k,
    temperature,
    length_penalty,
    num_beams,
    repetition_penalty,
    max_mel_tokens,
    max_text_tokens_per_segment,
):
    """Open the save-preset modal and populate the preview."""
    preview = _format_preset_preview(
        prompt_audio, emo_control_method, emo_ref_path, emo_weight,
        vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
        emo_text, emo_random,
        do_sample, top_p, top_k, temperature,
        length_penalty, num_beams, repetition_penalty,
        max_mel_tokens, max_text_tokens_per_segment,
    )
    return (
        gr.update(visible=True),
        gr.update(value=preview),
        gr.update(value=""),
    )


def confirm_save_preset_from_modal(
    name,
    prompt_audio,
    emo_control_method,
    emo_ref_path,
    emo_weight,
    vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
    emo_text,
    emo_random,
    do_sample,
    top_p,
    top_k,
    temperature,
    length_penalty,
    num_beams,
    repetition_penalty,
    max_mel_tokens,
    max_text_tokens_per_segment,
):
    """Save the preset and close the modal."""
    result = on_preset_save(
        name,
        prompt_audio,
        emo_control_method,
        emo_ref_path,
        emo_weight,
        vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
        emo_text,
        emo_random,
        do_sample,
        top_p,
        top_k,
        temperature,
        length_penalty,
        num_beams,
        repetition_penalty,
        max_mel_tokens,
        max_text_tokens_per_segment,
    )
    return (
        gr.update(visible=False),  # modal
        result[0],  # load_preset_dropdown
        result[1],  # manage_preset_dropdown
    )


def close_save_preset_modal():
    """Close the save-preset modal without saving."""
    return gr.update(visible=False)


def gen_single(emo_control_method,prompt, text,
               lang_choice,
               emo_ref_path, emo_weight,
               vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
               emo_text,emo_random,
               max_text_tokens_per_segment=120,
               duration_factor=1.0,
                *args, progress=gr.Progress()):
    output_path = None
    if not output_path:
        output_path = os.path.join("outputs", f"spk_{int(time.time())}.wav")
    # set gradio progress
    tts.gr_progress = progress
    do_sample, top_p, top_k, temperature, \
        length_penalty, num_beams, repetition_penalty, max_mel_tokens = args

    kwargs = {
        "do_sample": bool(do_sample),
        "top_p": float(top_p),
        "top_k": int(top_k) if int(top_k) > 0 else None,
        "temperature": float(temperature),
        "length_penalty": float(length_penalty),
        "num_beams": num_beams,
        "repetition_penalty": float(repetition_penalty),
        "max_mel_tokens": int(max_mel_tokens),
        # "typical_sampling": bool(typical_sampling),
        # "typical_mass": float(typical_mass),
    }
    if type(emo_control_method) is not int:
        emo_control_method = emo_control_method.value
    if emo_control_method == 0:  # emotion from speaker
        emo_ref_path = None  # remove external reference audio
    if emo_control_method == 1:  # emotion from reference audio
        pass
    if emo_control_method == 2:  # emotion from custom vectors
        vec = [vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8]
        vec = tts.normalize_emo_vec(vec, apply_bias=True)
    else:
        # don't use the emotion vector inputs for the other modes
        vec = None

    if emo_text == "":
        # erase empty emotion descriptions; `infer()` will then automatically use the main prompt
        emo_text = None

    print(f"Emo control mode:{emo_control_method},weight:{emo_weight},vec:{vec}")
    infer_kwargs = dict(
        spk_audio_prompt=prompt, text=text,
        output_path=output_path,
        emo_audio_prompt=emo_ref_path, emo_alpha=emo_weight,
        emo_vector=vec,
        use_emo_text=(emo_control_method==3), emo_text=emo_text, use_random=emo_random,
        verbose=cmd_args.verbose,
        max_text_tokens_per_segment=int(max_text_tokens_per_segment),
        **kwargs,
    )
    if IS_V25:
        infer_kwargs["lang"] = lang_choice or "ZH"
        infer_kwargs["duration_factor"] = float(duration_factor)
    output = tts.infer(**infer_kwargs)
    return gr.update(value=output,visible=True)

def update_prompt_audio():
    update_button = gr.update(interactive=True)
    return update_button

def create_warning_message(warning_text):
    return gr.HTML(f"<div style=\"padding: 0.5em 0.8em; border-radius: 0.5em; background: #ffa87d; color: #000; font-weight: bold\">{html.escape(warning_text)}</div>")

def create_experimental_warning_message():
    return create_warning_message(i18n('提示：此功能为实验版，结果尚不稳定，我们正在持续优化中。'))

def build_infer_kwargs(emo_control_method, emo_ref_path, emo_weight,
                       vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                       emo_text, emo_random, max_text_tokens_per_segment, advanced_args,
                       version_args=None):
    """Batch counterpart of gen_single's argument handling: the UI's
    emotion/advanced/version widgets -> tts.infer() kwargs (same rules)."""
    do_sample, top_p, top_k, temperature, \
        length_penalty, num_beams, repetition_penalty, max_mel_tokens = advanced_args
    kwargs = {
        "do_sample": bool(do_sample),
        "top_p": float(top_p),
        "top_k": int(top_k) if int(top_k) > 0 else None,
        "temperature": float(temperature),
        "length_penalty": float(length_penalty),
        "num_beams": num_beams,
        "repetition_penalty": float(repetition_penalty),
        "max_mel_tokens": int(max_mel_tokens),
    }
    if type(emo_control_method) is not int:
        emo_control_method = emo_control_method.value
    if emo_control_method == 0:  # emotion from speaker
        emo_ref_path = None
    if emo_control_method == 2:  # emotion from custom vectors
        vec = tts.normalize_emo_vec([vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8], apply_bias=True)
    else:
        vec = None
    if emo_text == "":
        emo_text = None
    kwargs.update({
        "emo_audio_prompt": emo_ref_path,
        "emo_alpha": emo_weight,
        "emo_vector": vec,
        "use_emo_text": (emo_control_method == 3),
        "emo_text": emo_text,
        "use_random": emo_random,
        "verbose": cmd_args.verbose,
        "max_text_tokens_per_segment": int(max_text_tokens_per_segment),
    })
    kwargs.update(version_args or {})
    return kwargs


def _version_args(lang_choice, duration_factor):
    """Extra tts.infer() arguments that only IndexTTS-2.5 takes."""
    if not IS_V25:
        return {}
    return {"lang": lang_choice or "EN", "duration_factor": float(duration_factor or 1.0)}


def run_one_inference(prompt, text, output_path, emo_control_method, emo_ref_path, emo_weight,
                      vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                      emo_text, emo_random, max_text_tokens_per_segment, advanced_args,
                      progress_callable=None, version_args=None):
    """One tts.infer() call for one batch segment."""
    tts.gr_progress = progress_callable
    kwargs = build_infer_kwargs(emo_control_method, emo_ref_path, emo_weight,
                                vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                                emo_text, emo_random, max_text_tokens_per_segment, advanced_args,
                                version_args)
    print(f"Emo control mode:{emo_control_method},weight:{emo_weight},vec:{kwargs.get('emo_vector')}")
    return tts.infer(spk_audio_prompt=prompt, text=text, output_path=output_path, **kwargs)


# ---------------------------------------------------------------------------
# Audiobook batch processing (books -> chapters -> segments -> wav/m4b/mp3)
# ---------------------------------------------------------------------------

_INVALID_FS_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_filename(name: str) -> str:
    """Strip characters illegal in filenames on Windows/Unix; fall back to 'untitled'."""
    name = name.strip().strip(".")
    name = _INVALID_FS_CHARS.sub("_", name)
    return (name or "untitled")[:150]


_TOC_LEADER_RE = re.compile(r"(?:\.\s?){4,}|_{4,}|·{4,}")
_TOC_LEADER_LINE_RE = re.compile(r"^.{1,200}?(?:(?:\.\s?){4,}|…{3,}|_{4,}|·{4,}|\t)\s*[0-9ivxlcdmIVXLCDM]{1,6}\s*$")
_TOC_ENTRY_RE = re.compile(
    r"^\s*(?:(?:chapter|part|book|volume|prologue|epilogue|interlude|section|appendix|afterword|"
    r"foreword|preface|introduction|acknowledg\w*|contents|glossary|notes?|bonus|extra|side ?story)\b"
    r"|\d{1,3}[.)]?\s|[ivxlcdm]{1,6}[.)]\s).{0,120}?\s\d{1,4}\s*$",
    re.IGNORECASE)
_TOC_HEADING_RE = re.compile(r"^\s*(?:table\s+of\s+contents|contents|toc|index)\s*:?\s*$", re.IGNORECASE)


def remove_table_of_contents(text):
    """Drops table-of-contents material so it isn't read aloud:
    - any line with dot/underscore leaders ending in a page number
      ("Chapter 3 — Wednesday.......43") -- never meaningful as speech;
    - runs of >= 3 TOC-style entries ("Chapter 3 — Wednesday 43"), allowing a
      wrapped title line between entries, plus a "Contents" heading right above.
    Real chapter headings in the body have no trailing page number, so they stay.
    Remaining long dot runs are collapsed to a plain ellipsis."""
    lines = text.split("\n")
    # a TOC entry: leader + page number, "Chapter 3 — Title 43", or a bare
    # chapter-heading line ("Chapter 3: Title") -- 3+ of those in a row with no
    # prose between them can only be a contents list
    is_entry = [bool(_TOC_LEADER_LINE_RE.match(l) or _TOC_ENTRY_RE.match(l)
                     or (len(l.strip()) <= 100 and _CHAPTER_HEADING_RE.match(l.strip())))
                for l in lines]
    drop = [bool(_TOC_LEADER_LINE_RE.match(l)) for l in lines]

    i, n = 0, len(lines)
    while i < n:
        if not is_entry[i]:
            i += 1
            continue
        # extend the run; tolerate one short non-entry line (a wrapped title or blank)
        j, count, last = i, 0, i
        seen = set()
        while j < n:
            key = re.sub(r"\W+", " ", lines[j]).strip().lower()
            if is_entry[j] and key in seen:
                break  # an entry repeating: the contents list is over, the book starts here
            if is_entry[j]:
                seen.add(key)
                count += 1
                last = j
                j += 1
            elif j + 1 < n and is_entry[j + 1] and len(lines[j].strip()) < 80:
                j += 1
            else:
                break
        if count >= 3:
            for k in range(i, last + 1):
                drop[k] = True
            # heading ("Contents") within the 3 lines above the run
            for k in range(max(0, i - 3), i):
                if _TOC_HEADING_RE.match(lines[k]):
                    for m in range(k, i):
                        drop[m] = True
                    break
        i = last + 1

    removed = sum(drop)
    if removed:
        print(f">> removed {removed} table-of-contents line(s) from the extracted text")
    kept = [l for l, d in zip(lines, drop) if not d]
    return _TOC_LEADER_RE.sub("... ", "\n".join(kept))


def extract_text_from_path(file_path: str) -> str:
    return remove_table_of_contents(_extract_raw_text(file_path))


def _extract_raw_text(file_path: str) -> str:
    """Pure text extraction for .txt/.pdf/.epub. Raises ValueError for an
    unsupported type or a missing optional dependency, RuntimeError for a parse
    failure. No gr.* calls, so this is safe to call in a loop without spamming toasts."""
    text = ""

    if file_path.endswith(".txt"):
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

    elif file_path.endswith(".pdf"):
        _, pages = _pdf_pages(file_path)
        text = "".join(p + "\n" for p in pages if p)

    elif file_path.endswith(".epub"):
        _, docs = _epub_documents(file_path)
        text = "".join(t + "\n" for _, t in docs)

    else:
        raise ValueError(f"Unsupported file type: {file_path}. Please upload a .txt, .pdf, or .epub file.")

    return text


def _pdf_pages(file_path):
    """Returns (reader, [page_text, ...])."""
    if pypdf is None:
        raise ValueError("pypdf library not found. Please install it with 'pip install pypdf' to read PDF files.")
    try:
        reader = pypdf.PdfReader(file_path)
        return reader, [(page.extract_text() or "") for page in reader.pages]
    except Exception as e:
        raise RuntimeError(f"There was an error reading the file: {str(e)}") from e


def _epub_documents(file_path):
    """Returns (book, [(item, text), ...]) in reading (spine) order, without the
    EPUB's own navigation / table-of-contents page."""
    if ebooklib is None or BeautifulSoup is None:
        raise ValueError("EbookLib or beautifulsoup4 not installed. Run 'pip install EbookLib beautifulsoup4 lxml' to read EPUB files.")
    try:
        book = epub.read_epub(file_path)
        # follow the spine (the book's reading order); manifest order is
        # arbitrary and can put e.g. the afterword first
        spine_items = [book.get_item_with_id(idref) for idref, _ in book.spine]
        spine_items = [it for it in spine_items
                       if it is not None and it.get_type() == ebooklib.ITEM_DOCUMENT]
        if not spine_items:
            spine_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
        docs = []
        for item in spine_items:
            if isinstance(item, epub.EpubNav) or re.search(
                    r"(^|[/_\-.])(nav|toc|contents)([_\-.]|$)", item.get_name() or "", re.IGNORECASE):
                continue
            soup = BeautifulSoup(item.get_content(), 'lxml')
            # newline between text blocks so paragraphs/lines don't get glued together
            docs.append((item, soup.get_text("\n", strip=True)))
        return book, docs
    except Exception as e:
        raise RuntimeError(f"There was an error reading the file: {str(e)}") from e


# ---------------------------------------------------------------------------
# Chapter detection, used to put chapter markers into exported audiobooks.
# Sources, best first: PDF bookmarks, the EPUB's table of contents, and
# finally chapter-style heading lines in the text itself.
# ---------------------------------------------------------------------------

_NUM_WORDS = (r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
              r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
              r"seventy|eighty|ninety|hundred")
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:prologue|epilogue|interlude|afterword|foreword|preface|introduction|"
    r"(?:chapter|part|book|act)\s+(?:\d{1,4}|[ivxlcdm]{1,7}|(?:" + _NUM_WORDS + r")(?:[\s-](?:" + _NUM_WORDS + r"))?)"
    r")\b(?:\s*(?:[:.—–\-]\s*)?\S.{0,90})?$",
    re.IGNORECASE)
_BARE_CHAPTER_RE = re.compile(r"^(?:chapter|part|book|act)\s+\S+$", re.IGNORECASE)
_NON_CHAPTER_TITLE_RE = re.compile(
    r"^\s*(?:table\s+of\s+contents|contents|toc|index|cover|title\s*page|copyright)\s*$", re.IGNORECASE)
MIN_CHAPTER_CHARS = 300


def _find_title_in(text, title):
    """Character offset of a chapter title inside text (case/whitespace
    insensitive, first ~25 chars of the title), or -1."""
    words = re.findall(r"\w+", title)[:5]
    if not words:
        return -1
    m = re.search(r"\W+".join(re.escape(w) for w in words), text, re.IGNORECASE)
    return m.start() if m else -1


def _chapters_from_marks(full_text, marks, default_title):
    """marks: [(char_offset, title)] -> [(title, text)]. Text before the first
    mark becomes an 'Opening' chapter if substantial, otherwise it is merged
    into the first chapter. Near-empty chapters (e.g. a 'Part 1' title page)
    are merged into the following chapter."""
    marks = sorted({off: t for off, t in reversed(marks)}.items())  # first title wins per offset
    raw = []
    if marks:
        raw.append(("Opening", full_text[:marks[0][0]]))
        for i, (off, title) in enumerate(marks):
            end = marks[i + 1][0] if i + 1 < len(marks) else len(full_text)
            raw.append((title.strip(), full_text[off:end]))
    else:
        raw.append((default_title, full_text))

    chapters = []
    carry = ""
    for idx, (title, text) in enumerate(raw):
        text = remove_table_of_contents(text)
        if _NON_CHAPTER_TITLE_RE.match(title) and len(text.strip()) < MIN_CHAPTER_CHARS * 3:
            carry += text + "\n"
            continue
        if idx == 0 and len(raw) > 1 and len(text.strip()) < MIN_CHAPTER_CHARS:
            carry += text + "\n"   # tiny title page: read it at the start of chapter 1
            continue
        if len(text.strip()) < 80 and idx + 1 < len(raw):
            carry += text + "\n"   # heading-only page, fold into the next chapter
            continue
        chapters.append((title or default_title, carry + text))
        carry = ""
    if carry.strip():
        if chapters:
            t, x = chapters[-1]
            chapters[-1] = (t, x + "\n" + carry)
        else:
            chapters.append((default_title, carry))
    return [(t, x) for t, x in chapters if x.strip()]


def _heading_marks(text):
    """Chapter-heading lines ('Chapter 3 — Title', 'Prologue', bare 'Chapter 3'
    followed by a short title line) as [(char_offset, title)]."""
    marks = []
    offset = 0
    lines = text.split("\n")
    last_off = -10 ** 9
    for i, line in enumerate(lines):
        s = line.strip()
        if 0 < len(s) <= 100 and _CHAPTER_HEADING_RE.match(s) and offset - last_off >= MIN_CHAPTER_CHARS:
            title = s
            if _BARE_CHAPTER_RE.match(s):
                for nxt in lines[i + 1:i + 3]:
                    nxt = nxt.strip()
                    if nxt:
                        if len(nxt) <= 70 and not re.search(r"[.,;!?\"”’]$", nxt) and not nxt.isdigit():
                            title = f"{s}: {nxt}"
                        break
            marks.append((offset, title))
            last_off = offset
        offset += len(line) + 1
    return marks


def _outline_level(entries):
    """entries: [(depth, title, pos)] -> the depth level that best represents
    chapters (top level, unless it has fewer than 2 real entries)."""
    for depth in sorted({d for d, _, _ in entries}):
        level = [(t, p) for d, t, p in entries if d == depth and not _NON_CHAPTER_TITLE_RE.match(t or "")]
        if len(level) >= 2:
            return [(t, p) for d, t, p in entries if d == depth]
    return [(t, p) for d, t, p in entries]


def extract_chapters(file_path, default_title="Chapter 1"):
    """Returns [(chapter_title, chapter_text)] for a .txt/.pdf/.epub file,
    table-of-contents material removed. Always at least one chapter."""
    marks = []
    if file_path.endswith(".pdf"):
        reader, pages = _pdf_pages(file_path)
        page_offsets, full_text = [], ""
        for p in pages:
            page_offsets.append(len(full_text))
            full_text += (p + "\n") if p else ""
        entries = []

        def walk(nodes, depth):
            for node in nodes:
                if isinstance(node, list):
                    walk(node, depth + 1)
                else:
                    try:
                        entries.append((depth, str(node.title), reader.get_destination_page_number(node)))
                    except Exception:
                        pass
        try:
            walk(reader.outline, 0)
        except Exception:
            entries = []
        for title, page in _outline_level(entries):
            if page is None or not (0 <= page < len(pages)):
                continue
            within = _find_title_in(pages[page], title)
            marks.append((page_offsets[page] + max(within, 0), title))

    elif file_path.endswith(".epub"):
        book, docs = _epub_documents(file_path)
        doc_offsets, doc_by_name, full_text = {}, {}, ""
        for item, t in docs:
            name = os.path.basename(item.get_name() or "")
            doc_offsets[name] = len(full_text)
            doc_by_name[name] = (item, t)
            full_text += t + "\n"
        soups, last_in_doc = {}, {}

        def anchor_offset(name, fragment):
            """Position of an in-document anchor (#id) within that document's
            text -- for EPUBs that keep several chapters in one file."""
            item, text = doc_by_name[name]
            if name not in soups:
                soups[name] = BeautifulSoup(item.get_content(), "lxml")
            el = soups[name].find(id=fragment) or soups[name].find(attrs={"name": fragment})
            if el is None:
                return None
            for node in [el] + list(itertools.islice(el.next_elements, 200)):
                s = node.get_text(" ", strip=True) if hasattr(node, "get_text") else str(node).strip()
                if s:
                    pos = text.find(s.split("\n")[0][:80], last_in_doc.get(name, 0))
                    return pos if pos >= 0 else None
            return None
        entries = []

        def walk_toc(nodes, depth):
            for node in nodes:
                if isinstance(node, tuple):
                    sec, children = node
                    entries.append((depth, getattr(sec, "title", ""), getattr(sec, "href", "")))
                    walk_toc(children, depth + 1)
                elif hasattr(node, "href"):
                    entries.append((depth, node.title, node.href))
        try:
            walk_toc(book.toc, 0)
        except Exception:
            entries = []
        from urllib.parse import unquote
        for title, href in _outline_level(entries):
            path, _, fragment = unquote(href or "").partition("#")
            name = os.path.basename(path)
            if name not in doc_offsets:
                continue
            within = anchor_offset(name, fragment) if fragment else 0
            if within is None:
                within = 0
            last_in_doc[name] = within
            marks.append((doc_offsets[name] + within, title))

    elif file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            full_text = f.read()
    else:
        raise ValueError(f"Unsupported file type: {file_path}. Please upload a .txt, .pdf, or .epub file.")

    if len(marks) < 2:
        cleaned = remove_table_of_contents(full_text)
        heading = _heading_marks(cleaned)
        if len(heading) >= 2:
            return _chapters_from_marks(cleaned, heading, default_title)
    return _chapters_from_marks(full_text, marks, default_title)


# ---------------------------------------------------------------------------
# Book images: cover + per-chapter illustrations from EPUB/PDF, for audiobook
# artwork. EPUB: the declared cover (OPF <meta name="cover"> / EPUB3
# cover-image), else the first picture of the book; illustrations are the
# <img>/<svg:image> pictures inside each chapter's documents. PDF: pictures
# embedded in the pages. Picture-only pages (light-novel colour inserts,
# full-page illustrations) belong to the chapter whose text follows them.
# ---------------------------------------------------------------------------

IMAGE_MIN_SIDE = 300          # smaller pictures are ornaments, dividers, gaiji glyphs
COVER_SEARCH_UNITS = 2        # a PDF cover must be on its first pages


def _norm_for_match(text):
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def _image_info(data):
    """(usable, file extension) for raw image bytes."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            fmt = (im.format or "").lower()
    except Exception:
        return False, None
    ext = {"jpeg": "jpg", "mpo": "jpg"}.get(fmt, fmt)
    return min(w, h) >= IMAGE_MIN_SIDE and ext in ("jpg", "png", "gif", "webp", "bmp"), ext


def _epub_cover_bytes(book):
    def by_id(item_id):
        item = book.get_item_with_id(item_id) if item_id else None
        return item.get_content() if item is not None else None
    try:  # EPUB2: <meta name="cover" content="item-id"/>
        for _, attrs in book.get_metadata("OPF", "cover"):
            data = by_id((attrs or {}).get("content"))
            if data:
                return data
    except Exception:
        pass
    for item in book.get_items_of_type(ebooklib.ITEM_COVER):  # EPUB3 properties="cover-image"
        return item.get_content()
    for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):  # last resort: an image named "cover"
        if "cover" in os.path.basename(item.get_name() or "").lower():
            return item.get_content()
    return None


def _book_units(file_path):
    """Reading-order units [(text, [image bytes])] (EPUB documents / PDF pages)
    plus the declared cover image bytes, if the format has one."""
    units, cover = [], None
    if file_path.endswith(".epub"):
        book, docs = _epub_documents(file_path)
        cover = _epub_cover_bytes(book)
        for item, text in docs:
            soup = BeautifulSoup(item.get_content(), "lxml")
            base = posixpath.dirname(item.get_name() or "")
            units.append((text[:400], []))  # the document's start: places pictures from earlier picture-only pages
            for tag in soup.find_all(["img", "image"]):
                ref = tag.get("src") or tag.get("xlink:href") or tag.get("href")
                if not ref or ref.startswith("data:"):
                    continue
                target = book.get_item_with_href(posixpath.normpath(posixpath.join(base, unquote(ref.split("#")[0]))))
                if target is None:
                    continue
                # each picture is placed by the text right after it (one EPUB file can hold many chapters)
                follow, n = [], 0
                for node in tag.next_elements:
                    if isinstance(node, str) and node.strip():
                        follow.append(node.strip())
                        n += len(node.strip())
                        if n >= 300:
                            break
                units.append((" ".join(follow), [target.get_content()]))
    elif file_path.endswith(".pdf"):
        reader, pages = _pdf_pages(file_path)
        for page, text in zip(reader.pages, pages):
            images = []
            try:
                # only pictures the page actually draws: some PDFs list every
                # picture of the book in every page's resources
                contents = page.get_contents()
                drawn = {str(a[0]) for a, op in contents.operations if op == b"Do"} if contents is not None else set()
                for key in page.images.keys():
                    top = key[0] if isinstance(key, list) else key
                    if str(top) in drawn:
                        images.append(page.images[key].data)
            except Exception:
                pass
            units.append((text, images))
    return units, cover


def extract_book_images(file_path, chapters, out_dir):
    """Saves the book's cover and chapter illustrations into out_dir.
    chapters: [(title, text)] as returned by extract_chapters().
    Returns {"cover": path or None, "chapters": [[paths], ...]} aligned with chapters."""
    result = {"cover": None, "chapters": [[] for _ in chapters]}
    units, cover_bytes = _book_units(file_path)
    if not units and not cover_bytes:
        return result

    # locate a unit's chapter by finding a stretch of its text inside a chapter's text
    starts, joined = [], ""
    for _, text in chapters:
        starts.append(len(joined))
        joined += _norm_for_match(text)

    def chapter_of(text):
        n = _norm_for_match(text)
        for probe in (n[len(n) // 2:len(n) // 2 + 60], n[:60], n[-60:]):  # middle first: skips page headers
            if len(probe) >= 20:
                pos = joined.find(probe)
                if pos >= 0:
                    return bisect.bisect_right(starts, pos) - 1
        return None

    os.makedirs(out_dir, exist_ok=True)
    seen, counts = set(), {}

    def save(data, stem):
        usable, ext = _image_info(data)
        digest = hashlib.md5(data).hexdigest()
        if not usable or digest in seen:
            return None
        seen.add(digest)
        path = os.path.join(out_dir, f"{stem}.{ext}")
        with open(path, "wb") as f:
            f.write(data)
        return path

    if cover_bytes:
        result["cover"] = save(cover_bytes, "cover")
    if result["cover"] is None:  # no declared cover: first real picture on the opening pages
        for _, images in units[:COVER_SEARCH_UNITS]:
            for data in images:
                result["cover"] = save(data, "cover")
                if result["cover"]:
                    break
            if result["cover"]:
                break

    def assign(ch, data):
        path = save(data, f"ch{ch + 1:02d}_{counts.get(ch, 0) + 1:02d}")
        if path:
            counts[ch] = counts.get(ch, 0) + 1
            result["chapters"][ch].append(path)

    waiting = []  # pictures on picture-only pages, waiting for the next page with text
    last_ch = 0
    for text, images in units:
        ch = chapter_of(text) if text.strip() else None
        waiting.extend(images)
        if ch is not None:
            for data in waiting:
                assign(ch, data)
            waiting, last_ch = [], ch
    for data in waiting:  # pictures after the last text belong to the last chapter
        assign(last_ch, data)
    return result


def load_text_from_file(file_obj):
    if file_obj is None:
        return ""  # No file, do nothing

    try:
        text = extract_text_from_path(file_obj.name)
    except (ValueError, RuntimeError) as e:
        gr.Warning(str(e))
        return ""

    gr.Info(i18n("文件加载成功！文本已填充到下方文本框。"))
    return text


# ---------------------------------------------------------------------------
# Batch processing: queue several files, process them one after another,
# save each output under its source filename, and support pause/stop/resume
# (including resuming after the webui service itself has been restarted).
# All of this is orchestration around IndexTTS2's existing public methods
# (tts.infer, tts.tokenizer.split_segments, tts.insert_interval_silence).
# Long texts are tokenized in small chunks (tokenize_long_text) and each
# file's segments are cached in its segment folder (segments.json).
# ---------------------------------------------------------------------------

SEGMENT_SAMPLING_RATE = 22050  # matches the hardcoded rate in infer_v2.py's infer_generator

BATCH_CONTROL = {"pause_requested": False, "stop_requested": False,
                 "auto_export": "m4b",  # "off" | "m4b" | "mp3"; set from the batch tab
                 "parallel_workers": 1}  # segments generated at the same time (1 = sequential)


def start_auto_export(wav_path, fmt):
    """Exports a just-finished book (all chapters) on a background thread, so
    the batch can move on to the next book while ffmpeg encodes."""
    def work():
        try:
            book = load_book_chapters(wav_path)
            _, msg = export_audiobook(wav_path, list(range(len(book["chapters"]))), fmt)
            print(f">> auto-export: {msg}")
        except Exception as e:
            print(f">> auto-export of '{wav_path}' failed: {e}")
            traceback.print_exc()
    threading.Thread(target=work, name=f"auto-export {os.path.basename(wav_path)}").start()


def resolve_output_path(stem, used_stems, out_dir="outputs"):
    """Auto-suffixing collision resolution: chapter1.wav, chapter1_2.wav, ...
    Checks both in-batch reuse (used_stems) and pre-existing files on disk,
    so a name is never silently overwritten or skipped."""
    n = used_stems.get(stem, 0)
    while True:
        candidate_name = f"{stem}.wav" if n == 0 else f"{stem}_{n}.wav"
        candidate_path = os.path.join(out_dir, candidate_name)
        if not os.path.exists(candidate_path):
            used_stems[stem] = n + 1
            return candidate_path
        n += 1


def new_job_id():
    return time.strftime("batch_%Y%m%d_%H%M%S")


def job_dir(job_id):
    return os.path.join(TASKS_DIR, job_id)


def manifest_path(job_id):
    return os.path.join(job_dir(job_id), "manifest.json")


def load_manifest(job_id):
    with open(manifest_path(job_id), "r", encoding="utf-8") as f:
        return json.load(f)


def save_manifest(job_id, manifest):
    """Written to a temp file first, so a crash mid-write can't destroy the job."""
    path = manifest_path(job_id)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):
        try:
            os.replace(path + ".tmp", path)
            return
        except PermissionError:  # Windows: someone is reading it right now
            if attempt == 19:
                raise
            time.sleep(0.1)


def list_incomplete_jobs():
    """Scans outputs/tasks/*/manifest.json for jobs not yet fully done, for the
    'resume after restart' dropdown. Newest first."""
    choices = []
    for entry in sorted(glob.glob(os.path.join(TASKS_DIR, "*", "manifest.json")), reverse=True):
        try:
            with open(entry, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("control", {}).get("status") != "done":
            items = manifest.get("items", [])
            done = sum(1 for it in items if it["status"] == "done")
            choices.append(f"{manifest['job_id']} ({done}/{len(items)} done)")
    return choices


def job_id_from_choice(choice):
    # dropdown label is "<job_id> (n/m done)"; job_id itself has no spaces
    return choice.split(" ")[0] if choice else None


def segment_dir(job_id, item):
    return os.path.join(job_dir(job_id), "segments", f"{item['index']:03d}_{item['stem']}")


def segment_path(job_id, item, seg_idx):
    return os.path.join(segment_dir(job_id, item), f"seg_{seg_idx:04d}.wav")


TOKENIZE_CHUNK_CHARS = 2000


def _split_long_line(line, limit):
    """Breaks a single over-long line into pieces <= limit chars, preferring
    sentence punctuation, then commas, then whitespace, then a hard cut."""
    pieces = []
    while len(line) > limit:
        window = line[:limit]
        cut = 0
        for pattern in (r"[.!?;。！？；…]\s*", r"[,，、:：]\s*", r"\s+"):
            matches = [m.end() for m in re.finditer(pattern, window)]
            matches = [c for c in matches if c >= limit // 3]
            if matches:
                cut = matches[-1]
                break
        if cut == 0:
            cut = limit
        pieces.append(line[:cut])
        line = line[cut:]
    if line:
        pieces.append(line)
    return pieces


def tokenize_long_text(text, chunk_chars=TOKENIZE_CHUNK_CHARS):
    """tts.tokenizer.tokenize() on a whole book is extremely slow and memory
    hungry (the text normalizer is built for sentence-length input and scales
    badly). Tokenize in ~chunk_chars pieces cut at line/sentence boundaries
    and concatenate the token lists instead."""
    tokens = []
    buf, buf_len = [], 0

    def flush():
        nonlocal buf, buf_len
        if buf:
            chunk = "\n".join(buf)
            if chunk.strip():
                tokens.extend(tts.tokenizer.tokenize(chunk))
        buf, buf_len = [], 0

    for line in text.splitlines():
        for piece in _split_long_line(line, chunk_chars):
            if buf_len + len(piece) > chunk_chars:
                flush()
            buf.append(piece)
            buf_len += len(piece) + 1
    flush()
    return tokens


def _flatten_lines_v25(text):
    """IndexTTS-2.5 splits segments at newlines too, so the hard line wraps of
    PDF text would cut sentences apart. Join wrapped lines into running text,
    ending short unpunctuated lines (chapter headings, titles) with a period
    so they still get a pause."""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if not re.search(r"\w", s):
            # scene breaks like "*   *   *" -- nothing to read, just end the sentence before it
            if out and not re.search(r"[.!?…]$", out[-1]):
                out[-1] += "."
            continue
        if out and len(out[-1]) < 50 and not re.search(r"[.!?…:;,\"”’)\]—–\-]$", out[-1]):
            out[-1] += "."
        out.append(s)
    return " ".join(out)


def split_text_into_segments(text, max_text_tokens_per_segment):
    """One chapter's text -> list of segment strings, using the loaded model's
    own splitter (IndexTTS-2 token splitting / IndexTTS-2.5 token-budget splitting)."""
    if IS_V25:
        flat = _flatten_lines_v25(text)
        if not flat.strip():
            return []
        return [s for s in tts.split_text_by_tokens(flat, int(max_text_tokens_per_segment), "<|en|> ")
                if s.strip()]
    tokens = tokenize_long_text(text)
    if not tokens:
        return []
    return [''.join(s) for s in tts.tokenizer.split_segments(tokens, int(max_text_tokens_per_segment))]


def segments_cache_path(job_id, item):
    return os.path.join(segment_dir(job_id, item), "segments.json")


def compute_item_segments(job_id, item, max_text_tokens_per_segment):
    """Extracts + tokenizes + splits one item's text and caches the result to
    disk, so a job only pays the tokenization cost once (not again on every
    resume) and resumed jobs always see exactly the same segments.
    Each chapter is segmented on its own, so no segment straddles a chapter
    boundary, and the chapter start segments are cached alongside."""
    chapters = extract_chapters(item["stored_input_path"], default_title=item["stem"])
    segments, chapter_marks = [], []
    for title, text in chapters:
        chapter_segments = split_text_into_segments(text, max_text_tokens_per_segment)
        if not chapter_segments:
            continue
        chapter_marks.append({"title": title, "start_seg": len(segments)})
        segments.extend(chapter_segments)
    if not segments:
        raise ValueError("Extracted text is empty")
    os.makedirs(segment_dir(job_id, item), exist_ok=True)
    with open(segments_cache_path(job_id, item), "w", encoding="utf-8") as f:
        json.dump({"max_text_tokens_per_segment": int(max_text_tokens_per_segment),
                   "model_version": cmd_args.version,
                   "segments": segments, "chapters": chapter_marks}, f, ensure_ascii=False)
    return segments


def _read_segments_cache(job_id, item):
    try:
        with open(segments_cache_path(job_id, item), "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def load_item_segments(job_id, item, max_text_tokens_per_segment):
    """Returns the cached segments if present and made with the same
    max-tokens setting, otherwise (re)computes them. A cache from before
    chapter support is rebuilt too, as long as nothing was synthesized yet."""
    cached = _read_segments_cache(job_id, item)
    if (cached and "segments" in cached
            and cached.get("max_text_tokens_per_segment") == int(max_text_tokens_per_segment)
            and ("chapters" in cached or item.get("segments_done", 0) > 0)):
        return cached["segments"]
    return compute_item_segments(job_id, item, max_text_tokens_per_segment)


def item_chapter_marks(job_id, item):
    """[{title, start_seg}] for an item, plus whether it is an estimate.
    Exact when the segment cache has chapters; for jobs segmented before
    chapter support, estimated by mapping each chapter's token count onto
    the existing segments (accurate to about one segment)."""
    cached = _read_segments_cache(job_id, item) or {}
    if "chapters" in cached:
        return cached["chapters"], False
    segs = cached.get("segments") or []
    if not segs:
        return [{"title": item["stem"], "start_seg": 0}], True
    chapters = extract_chapters(item["stored_input_path"], default_title=item["stem"])
    counts = [len(tokenize_long_text(text)) for _, text in chapters]
    seg_starts = [0]
    for s in segs:
        seg_starts.append(seg_starts[-1] + len(s))
    scale = seg_starts[-1] / max(1, sum(counts))
    marks, cum = [], 0
    for (title, _), count in zip(chapters, counts):
        if count == 0:
            continue
        target = cum * scale
        i = bisect.bisect_left(seg_starts, target)
        if i > 0 and (i >= len(seg_starts) or target - seg_starts[i - 1] < seg_starts[i] - target):
            i -= 1
        i = min(i, len(segs) - 1)
        if marks and i <= marks[-1]["start_seg"]:
            i = marks[-1]["start_seg"] + 1
        if i < len(segs):
            marks.append({"title": title, "start_seg": i})
        cum += count
    if not marks:
        marks = [{"title": item["stem"], "start_seg": 0}]
    marks[0]["start_seg"] = 0
    return marks, True


SEGMENT_SILENCE_MS = 200  # gap the final stitch puts between segments


def chapters_sidecar_path(wav_path):
    return os.path.splitext(wav_path)[0] + ".chapters.json"


def write_chapters_sidecar(job_id, item, seg_paths):
    """Saves '<output>.chapters.json' with each chapter's start/end time in the
    final stitched wav -- the segment folder is deleted right after, so this
    is what the audiobook export uses later."""
    marks, approximate = item_chapter_marks(job_id, item)
    silence = int(SEGMENT_SAMPLING_RATE * SEGMENT_SILENCE_MS / 1000.0)
    starts, pos = [], 0
    for i, p in enumerate(seg_paths):
        starts.append(pos)
        pos += sf.info(p).frames + (silence if i < len(seg_paths) - 1 else 0)
    total = pos
    chapters = []
    for k, m in enumerate(marks):
        start = starts[m["start_seg"]]
        end = starts[marks[k + 1]["start_seg"]] if k + 1 < len(marks) else total
        chapters.append({"title": m["title"], "start": round(start / SEGMENT_SAMPLING_RATE, 3),
                         "end": round(end / SEGMENT_SAMPLING_RATE, 3)})
    data = {"title": item["stem"], "source": item["original_name"], "source_path": item["stored_input_path"],
            "approximate": approximate, "duration": round(total / SEGMENT_SAMPLING_RATE, 3), "chapters": chapters}
    try:
        add_book_images(data, item["stored_input_path"], item["output_path"])
    except Exception as e:
        print(f">> could not extract images from '{item['original_name']}': {e}")
    save_book_chapters(item["output_path"], data)
    return data


def illustrations_dir(wav_path):
    return os.path.splitext(wav_path)[0] + " - illustrations"


def save_book_chapters(wav_path, book):
    with open(chapters_sidecar_path(wav_path), "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, indent=2)


def add_book_images(book, source_path, wav_path):
    """Extracts the source book's cover and illustrations next to the wav and
    records them in the chapter info (book["cover"], chapter["images"])."""
    chapters = extract_chapters(source_path, default_title=book.get("title") or "Chapter 1")
    out_dir = illustrations_dir(wav_path)
    found = extract_book_images(source_path, chapters, out_dir)
    book["cover"] = found["cover"]
    j = 0  # saved chapters are the extracted ones minus empty ones, in the same order
    for ch in book["chapters"]:
        ch["images"] = []
        for k in range(j, len(chapters)):
            if chapters[k][0] == ch["title"]:
                ch["images"], j = found["chapters"][k], k + 1
                break
    book["images_extracted"] = True
    if os.path.isdir(out_dir) and not os.listdir(out_dir):
        os.rmdir(out_dir)
    n = sum(len(ch["images"]) for ch in book["chapters"])
    print(f">> book images: cover {'found' if book['cover'] else 'not found'}, {n} chapter illustration(s)")


def _find_book_source(book):
    """The original book file for a finished wav: the recorded path, or (for
    books finished before image support) its copy in a batch job's inputs."""
    path = book.get("source_path")
    if path and os.path.exists(path):
        return path
    name = book.get("source")
    if not name:
        return None
    base, ext = os.path.splitext(name)
    wanted = {name, sanitize_filename(base) + ext}
    for candidate in sorted(glob.glob(os.path.join(TASKS_DIR, "*", "inputs", "*")), key=os.path.getmtime, reverse=True):
        if os.path.basename(candidate)[4:] in wanted:
            return candidate
    return None


def ensure_book_images(wav_path, book):
    """Extracts images for a book finished before image support (once)."""
    if book.get("images_extracted") or book.get("missing"):
        return book
    source = _find_book_source(book)
    if source:
        try:
            add_book_images(book, source, wav_path)
            save_book_chapters(wav_path, book)
        except Exception as e:
            print(f">> could not extract images from '{source}': {e}")
    return book


# ---------------------------------------------------------------------------
# Audiobook export: finished outputs/*.wav (+ .chapters.json) -> one .m4b with
# chapter markers, or one .mp3 per chapter. Needs ffmpeg on PATH.
# ---------------------------------------------------------------------------

AUDIOBOOK_DIR = os.path.join("outputs", "audiobooks")


def list_exportable_books():
    """Finished book wavs in outputs/, newest first, as (label, path)."""
    wavs = sorted(glob.glob(os.path.join("outputs", "*.wav")), key=os.path.getmtime, reverse=True)
    choices = []
    for w in wavs:
        stem = os.path.splitext(os.path.basename(w))[0]
        label = stem if os.path.exists(chapters_sidecar_path(w)) else f"{stem}  (no chapter info)"
        choices.append((label, w))
    return choices


def load_book_chapters(wav_path):
    """Chapter info for a finished wav; a single whole-file chapter if the
    wav was made before chapter support."""
    try:
        with open(chapters_sidecar_path(wav_path), "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        info = sf.info(wav_path)
        stem = os.path.splitext(os.path.basename(wav_path))[0]
        book = {"title": stem, "approximate": True, "duration": info.duration, "missing": True,
              "chapters": [{"title": stem, "start": 0.0, "end": info.duration}]}
        return book


def _fmt_duration(seconds):
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _ffmeta_escape(value):
    return re.sub(r"([=;#\\\n])", r"\\\1", str(value))


def _run_ffmpeg(args):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found on PATH. Install it (e.g. 'winget install ffmpeg') and restart the webui.")
    proc = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-800:]}")


def _remove_with_retry(path, attempts=10, delay=1.0):
    """Windows can keep a just-written file locked for a moment (e.g. an
    antivirus scan), so a single delete may fail; retry briefly."""
    for _ in range(attempts):
        if not os.path.exists(path):
            return
        try:
            os.remove(path)
            return
        except OSError:
            time.sleep(delay)
    print(f">> could not remove temporary file {path}")


def _selection_suffix(selected, total):
    if len(selected) == total:
        return ""
    if selected == list(range(selected[0], selected[-1] + 1)):
        return f" - ch {selected[0] + 1}" if len(selected) == 1 else f" - ch {selected[0] + 1}-{selected[-1] + 1}"
    return f" - {len(selected)} chapters"


_VOLUME_RE = re.compile(r"^(?P<series>.*?\w.*?)[\s,:(\[–—-]+(?:(?:volume|vol|book)\b[.\s]*|v\.?)"
                        r"(?P<num>\d{1,3}(?:\.\d)?)(?![\w])", re.IGNORECASE)


def parse_series_volume(title):
    """'My Series - Volume 1 Chapters 3-11' -> ('My Series', '1');
    None if the title has no recognisable volume number."""
    m = _VOLUME_RE.match(title.replace("_", " ").strip())
    if not m:
        return None
    series = m.group("series").strip(" ,:-–—([")
    num = m.group("num")
    num = num.lstrip("0") or "0"
    return (series, "0" + num if num.startswith(".") else num) if series else None


def audiobook_folder(title, whole_book, fmt):
    """Where an export goes. Audiobook servers want one folder per book:
    <series>/Volume N/. Partial exports, and titles without a volume number,
    go straight into AUDIOBOOK_DIR (a server would merge them into the book)."""
    parsed = parse_series_volume(title) if whole_book else None
    if not parsed:
        return None
    series, num = parsed
    return os.path.join(AUDIOBOOK_DIR, sanitize_filename(series), f"Volume {num}" + (" MP3" if fmt == "mp3" else ""))


def _save_folder_cover(cover, folder):
    """cover.jpg next to the audio: the artwork audiobook servers look for."""
    try:
        from PIL import Image
        with Image.open(cover) as im:
            im.convert("RGB").save(os.path.join(folder, "cover.jpg"), quality=95)
    except Exception as e:
        print(f">> could not save cover.jpg: {e}")


def _embed_chapter_pictures(m4b_path, cover, chapters):
    """Gives each M4B chapter its own picture (its first illustration, else the
    cover). Best effort: on failure the M4B simply keeps its normal cover."""
    paths = [next((p for p in ch.get("images", []) if _existing(p)), None) for ch in chapters]
    if not any(paths):
        return
    tmp = m4b_path + ".art.tmp"
    try:
        from PIL import Image
        from tools.add_m4b_art import add_art
        add_art(m4b_path, tmp, Image.open(cover or next(p for p in paths if p)),
                [Image.open(p) if p else None for p in paths])
        os.replace(tmp, m4b_path)
    except Exception as e:
        print(f">> could not add chapter pictures to '{m4b_path}': {e}")
        traceback.print_exc()
        _remove_with_retry(tmp)


def _existing(path):
    return path if path and os.path.exists(path) else None


def _copy_illustrations(book, selected, cover, dest_dir):
    """Copies the cover and the selected chapters' illustrations next to the
    exported audiobook, named by chapter. Returns how many were copied."""
    copied = 0
    if cover:
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copyfile(cover, os.path.join(dest_dir, "00 - cover" + os.path.splitext(cover)[1]))
        copied += 1
    for i in selected:
        ch = book["chapters"][i]
        for k, img in enumerate([p for p in ch.get("images", []) if _existing(p)], start=1):
            os.makedirs(dest_dir, exist_ok=True)
            shutil.copyfile(img, os.path.join(dest_dir, f"{i + 1:02d} - {sanitize_filename(ch['title'])} - {k}"
                                                        f"{os.path.splitext(img)[1]}"))
            copied += 1
    return copied


# ffmpeg arguments that embed input #N as front-cover artwork (re-encoded to JPEG,
# which every player and container accepts)
def _cover_args(input_index):
    return ["-map", f"{input_index}:v", "-c:v", "mjpeg", "-q:v", "3", "-vf", "scale='min(1400,iw)':-2",
            "-disposition:v:0", "attached_pic"]


def export_audiobook(wav_path, selected, fmt, bitrate_kbps=64, cover_override=None):
    """Returns (list of written files, summary message). The book's own cover
    (or cover_override, an image path) is embedded; chapter illustrations are
    copied next to the audiobook, and used as each chapter's MP3 artwork."""
    book = ensure_book_images(wav_path, load_book_chapters(wav_path))
    chapters = book["chapters"]
    selected = sorted(int(i) for i in (selected or []) if 0 <= int(i) < len(chapters))
    if not selected:
        raise ValueError("No chapters selected.")
    title = book.get("title") or os.path.splitext(os.path.basename(wav_path))[0]
    info = sf.info(wav_path)
    sr = info.samplerate
    bitrate = f"{int(bitrate_kbps)}k"
    os.makedirs(AUDIOBOOK_DIR, exist_ok=True)
    name = sanitize_filename(title + _selection_suffix(selected, len(chapters)))
    cover = _existing(cover_override) or _existing(book.get("cover"))
    n_images = _copy_illustrations(book, selected, cover, os.path.join(AUDIOBOOK_DIR, name + " - illustrations"))
    art_note = (f" Cover {'embedded' if cover else 'not found'}; "
                f"{n_images} picture(s) saved to '{name} - illustrations'." if n_images else
                " No cover or illustrations found.")
    whole_book = selected == list(range(len(chapters)))
    folder = audiobook_folder(title, whole_book, fmt)
    if folder:
        os.makedirs(folder, exist_ok=True)
        if cover:
            _save_folder_cover(cover, folder)

    if fmt == "m4b":
        out_path = os.path.join(folder or AUDIOBOOK_DIR, name + ".m4b")
        tmp_wav = os.path.join(AUDIOBOOK_DIR, f".{name}.tmp.wav")
        tmp_meta = os.path.join(AUDIOBOOK_DIR, f".{name}.ffmeta.txt")
        meta = [";FFMETADATA1", f"title={_ffmeta_escape(title)}", f"album={_ffmeta_escape(title)}",
                "genre=Audiobook"]
        source = wav_path if whole_book else tmp_wav
        try:
            if whole_book:
                # every chapter, in order: encode the book wav directly (no temporary copy)
                for ch in chapters:
                    meta += ["[CHAPTER]", f"TIMEBASE=1/{sr}", f"START={int(ch['start'] * sr)}",
                             f"END={int(ch['end'] * sr)}", f"title={_ffmeta_escape(ch['title'])}"]
            else:
                # copy just the selected chapters into one wav, recording where each lands
                with sf.SoundFile(tmp_wav, "w", samplerate=sr, channels=info.channels, subtype="PCM_16") as out:
                    pos = 0
                    for i in selected:
                        ch = chapters[i]
                        data = sf.read(wav_path, start=int(ch["start"] * sr), stop=int(ch["end"] * sr),
                                       dtype="int16", always_2d=True)[0]
                        out.write(data)
                        meta += ["[CHAPTER]", f"TIMEBASE=1/{sr}", f"START={pos}",
                                 f"END={pos + len(data)}", f"title={_ffmeta_escape(ch['title'])}"]
                        pos += len(data)
            with open(tmp_meta, "w", encoding="utf-8") as f:
                f.write("\n".join(meta) + "\n")
            args = ["-i", source, "-i", tmp_meta] + (["-i", cover] if cover else [])
            args += ["-map", "0:a", "-map_metadata", "1", "-map_chapters", "1", "-c:a", "aac", "-b:a", bitrate]
            args += _cover_args(2) if cover else []
            _run_ffmpeg(args + ["-movflags", "+faststart", "-f", "mp4", out_path])
            _embed_chapter_pictures(out_path, cover, [chapters[i] for i in selected])
        finally:
            for p in (tmp_wav, tmp_meta):
                _remove_with_retry(p)
        return [out_path], (f"Saved {out_path} ({len(selected)} chapter(s), "
                            f"{_fmt_duration(sum(chapters[i]['end'] - chapters[i]['start'] for i in selected))})."
                            + art_note)

    if fmt == "mp3":
        out_dir = folder or os.path.join(AUDIOBOOK_DIR, name)
        os.makedirs(out_dir, exist_ok=True)
        written = []
        for n, i in enumerate(selected, start=1):
            ch = chapters[i]
            out_path = os.path.join(out_dir, f"{i + 1:02d} - {sanitize_filename(ch['title'])}.mp3")
            # each chapter's artwork: its first illustration, else the book cover
            art = next((p for p in ch.get("images", []) if _existing(p)), None) or cover
            args = ["-ss", f"{ch['start']:.3f}", "-to", f"{ch['end']:.3f}", "-i", wav_path]
            args += (["-i", art] if art else []) + ["-map", "0:a"] + (_cover_args(1) if art else [])
            args += ["-c:a", "libmp3lame", "-b:a", bitrate, "-id3v2_version", "3",
                     "-metadata", f"title={ch['title']}", "-metadata", f"album={title}",
                     "-metadata", f"track={n}/{len(selected)}", "-metadata", "genre=Audiobook"]
            if art:
                args += ["-metadata:s:v", "title=Album cover", "-metadata:s:v", "comment=Cover (front)"]
            _run_ffmpeg(args + [out_path])
            written.append(out_path)
        return written, f"Saved {len(written)} MP3 file(s) to {out_dir}." + art_note

    raise ValueError(f"Unknown export format: {fmt}")


def create_job(files, max_text_tokens_per_segment):
    """Persists a fresh batch job: copies every uploaded file into the job's
    own inputs/ folder (so it survives even if Gradio's upload temp dir is
    cleared on restart), resolves each item's final output filename up front
    so it stays stable across pause/resume, and pre-tokenizes every file so
    the total segment count -- needed for the total-batch ETA -- is known
    before any synthesis starts. A file that fails to extract/tokenize here
    is marked failed immediately instead of only failing when its turn comes."""
    job_id = new_job_id()
    inputs_dir = os.path.join(job_dir(job_id), "inputs")
    os.makedirs(inputs_dir, exist_ok=True)

    used_stems = {}
    items = []
    for i, f in enumerate(files):
        original_name = os.path.basename(f.name)
        base, ext = os.path.splitext(original_name)
        stem = sanitize_filename(base)
        stored_input_path = os.path.join(inputs_dir, f"{i:03d}_{stem}{ext}")
        shutil.copyfile(f.name, stored_input_path)

        item = {
            "index": i,
            "original_name": original_name,
            "stored_input_path": stored_input_path,
            "stem": stem,
            "output_path": resolve_output_path(stem, used_stems),
            "status": "pending",
            "segments_total": 0,
            "segments_done": 0,
            "error": None,
        }
        try:
            t0 = time.time()
            segments = compute_item_segments(job_id, item, max_text_tokens_per_segment)
            item["segments_total"] = len(segments)
            print(f">> prepared '{original_name}': {len(segments)} segments in {time.time() - t0:.1f}s")
        except Exception as e:
            item["status"] = "failed"
            item["error"] = str(e)
        items.append(item)

    manifest = {"job_id": job_id, "model_version": cmd_args.version,
                "control": {"status": "running"}, "items": items}
    save_manifest(job_id, manifest)
    return job_id


def format_duration(seconds):
    """Human-readable duration for ETA display, e.g. '4m 12s', '1h 05m 00s'."""
    if seconds is None or seconds < 0:
        return "estimating..."
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class BatchProgress:
    """Combines outer file-index/N and inner segment-index/segments_total into
    one overall fraction, so a single gr.Progress bar reflects both batch
    position and per-segment position -- without any change to how
    infer_v2.py reports its own 0..1 progress for a single infer() call."""

    def __init__(self, progress, item_index, item_count, seg_index, seg_count, label):
        self._progress = progress
        self._item_index, self._item_count = item_index, item_count
        self._seg_index, self._seg_count = seg_index, max(seg_count, 1)
        self._label = label

    def __call__(self, value, desc=""):
        if self._progress is None:
            return
        seg_frac = (self._seg_index + max(0.0, min(1.0, value))) / self._seg_count
        overall = (self._item_index + seg_frac) / self._item_count
        self._progress(min(overall, 1.0),
                        desc=f"[{self._item_index + 1}/{self._item_count}] {self._label} "
                             f"- segment {self._seg_index + 1}/{self._seg_count}: {desc}")


# ---------------------------------------------------------------------------
# Parallel synthesis: worker 0 runs in this process (reusing `tts`); workers
# 1..N-1 are separate processes (batch_worker.py), each with its own model
# copy. Segments are handed to whichever worker is free, so the GPU stays
# busy while another worker is in its Python-bound token loop. Output is
# identical to sequential mode: same model, settings, and per-segment files.
# ---------------------------------------------------------------------------

class _LocalWorker:
    def __init__(self, wid, results):
        self.wid, self.results = wid, results
        self.ready, self.alive, self.busy = True, True, None
        self._tasks = queue.Queue()
        threading.Thread(target=self._run, daemon=True, name=f"tts-worker-{wid}").start()

    def submit(self, task):
        self.busy = task["key"]
        self._tasks.put(task)

    def _run(self):
        while True:
            task = self._tasks.get()
            start = time.time()
            try:
                tts.gr_progress = None
                tts.infer(spk_audio_prompt=task["prompt"], text=task["text"],
                          output_path=task["out"], **task["kwargs"])
                self.results.put(("done", self.wid, task["key"], time.time() - start))
            except Exception:
                self.results.put(("error", self.wid, task["key"], traceback.format_exc()))

    def check(self):
        pass

    def shutdown(self):
        pass


class _RemoteWorker:
    def __init__(self, wid, results):
        self.wid, self.results = wid, results
        self.ready, self.alive, self.busy = False, True, None
        self.conn = None
        authkey = secrets.token_hex(16)
        self._listener = Listener(("127.0.0.1", 0), authkey=authkey.encode())
        cmd = [sys.executable, os.path.join(current_dir, "batch_worker.py"),
               "--worker_id", str(wid), "--port", str(self._listener.address[1]),
               "--model_dir", cmd_args.model_dir]
        cmd += ["--version", cmd_args.version]
        cmd += [flag for flag, on in (("--half", HALF_PRECISION), ("--qwen_emo", LOAD_QWEN_EMO),
                                      ("--deepspeed", cmd_args.deepspeed),
                                      ("--cuda_kernel", cmd_args.cuda_kernel)) if on]
        env = dict(os.environ, INDEXTTS_WORKER_AUTHKEY=authkey, PYTHONUNBUFFERED="1")
        print(f">> starting parallel worker {wid} (loads its own model copy, ~1 min)")
        self.proc = subprocess.Popen(cmd, env=env, cwd=os.getcwd())
        threading.Thread(target=self._reader, daemon=True, name=f"tts-worker-{wid}-reader").start()

    def _reader(self):
        try:
            self.conn = self._listener.accept()
            while True:
                msg = self.conn.recv()
                if msg[0] == "ready":
                    self.ready = True
                    print(f">> parallel worker {self.wid} ready")
                else:
                    self.results.put(msg)
        except Exception:
            pass
        self.alive = False
        self.results.put(("dead", self.wid, None, None))

    def submit(self, task):
        self.busy = task["key"]
        self.conn.send(task)

    def check(self):
        if self.alive and self.proc.poll() is not None:
            self.alive = False
            self.results.put(("dead", self.wid, None, None))

    def shutdown(self):
        try:
            if self.conn is not None:
                self.conn.send(None)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class SynthesisPool:
    def __init__(self):
        self.results = queue.Queue()
        self.workers = [_LocalWorker(0, self.results)]
        self._next_id = 1
        self._lock = threading.Lock()

    def ensure(self, n):
        """Make sure n workers are alive (starting extra processes if needed)."""
        with self._lock:
            for w in self.workers:
                w.check()
            while sum(w.alive for w in self.workers) < n:
                self.workers.append(_RemoteWorker(self._next_id, self.results))
                self._next_id += 1

    def active(self, n):
        return [w for w in self.workers if w.alive][:max(1, n)]

    def by_id(self, wid):
        return next((w for w in self.workers if w.wid == wid), None)

    def check(self):
        for w in self.workers:
            w.check()

    def shutdown(self):
        for w in self.workers:
            w.shutdown()


_WORKER_POOL = None


def get_worker_pool():
    global _WORKER_POOL
    if _WORKER_POOL is None:
        _WORKER_POOL = SynthesisPool()
        atexit.register(_WORKER_POOL.shutdown)
    return _WORKER_POOL


def _run_item_parallel(job_id, manifest, item, item_count, segments, seg_paths, prompt, kwargs,
                       seg_durations, window, emit, progress):
    """Generates one item's remaining segments on several workers at once.
    item['segments_done'] only advances over a contiguous run of finished
    segments, so pause/stop/resume keep working exactly as in sequential mode
    (a segment finished out of order past a gap is simply redone on resume).
    Yields UI updates; returns "stopped" if the user stopped the batch."""
    name = item["original_name"]
    total = item["segments_total"]
    pool = get_worker_pool()
    pool.ensure(int(BATCH_CONTROL.get("parallel_workers", 1)))
    pending = list(range(item["segments_done"], total))
    finished = set()
    inflight = {}  # key -> seg_idx
    run_id = time.time_ns()  # results of an earlier, interrupted run must not count for this one
    paused_logged = False
    last_done_time = time.time()
    failure = None

    def dispatch():
        n = int(BATCH_CONTROL.get("parallel_workers", 1))
        for w in pool.active(n):
            if not pending:
                return
            if w.ready and w.alive and w.busy is None:
                seg_idx = pending.pop(0)
                key = (job_id, item["index"], seg_idx, run_id)
                inflight[key] = seg_idx
                w.submit({"key": key, "prompt": prompt, "text": ''.join(segments[seg_idx]),
                          "out": seg_paths[seg_idx], "kwargs": kwargs})

    while item["segments_done"] < total or inflight:
        holding = BATCH_CONTROL["stop_requested"] or BATCH_CONTROL["pause_requested"] or failure
        if not holding:
            paused_logged = False
            dispatch()
        elif not inflight:
            # everything in flight has landed; now act on stop/pause/failure
            if failure:
                raise RuntimeError(failure)
            if BATCH_CONTROL["stop_requested"]:
                manifest["control"]["status"] = "stopped"
                save_manifest(job_id, manifest)
                yield emit(f"Batch stopped by user during '{name}' "
                           f"({item['segments_done']}/{total} segments done).", current_item=item)
                return "stopped"
            if not paused_logged:
                yield emit(f"Paused during '{name}' ({item['segments_done']}/{total} segments done).",
                           current_item=item)
                paused_logged = True
            time.sleep(0.5)
            last_done_time = time.time()  # time spent paused must not count toward the ETA
            continue

        try:
            kind, wid, key, extra = pool.results.get(timeout=0.5)
        except queue.Empty:
            pool.check()
            continue
        worker = pool.by_id(wid)
        if kind == "dead":
            if worker is not None and worker.busy in inflight:
                seg_idx = inflight.pop(worker.busy)
                pending.insert(0, seg_idx)  # hand it to another worker
            if worker is not None:
                worker.busy = None
            yield emit(f"Parallel worker {wid} stopped unexpectedly; continuing with the others.",
                       current_item=item)
            continue
        if worker is not None and worker.busy == key:
            worker.busy = None
        if key not in inflight:
            continue  # stale result from an earlier item
        seg_idx = inflight.pop(key)
        if kind == "error":
            failure = failure or f"Segment {seg_idx + 1} failed on worker {wid}:\n{extra}"
            continue
        if not os.path.exists(seg_paths[seg_idx]):
            failure = failure or f"Inference produced no audio for segment {seg_idx + 1}"
            continue

        now = time.time()
        seg_durations.append(now - last_done_time)  # wall-clock per segment, i.e. effective speed
        del seg_durations[:-window]
        last_done_time = now
        finished.add(seg_idx)
        while item["segments_done"] in finished:
            finished.discard(item["segments_done"])
            item["segments_done"] += 1
        save_manifest(job_id, manifest)
        if progress is not None:
            progress(min(1.0, (item["index"] + item["segments_done"] / max(total, 1)) / item_count),
                     desc=f"[{item['index'] + 1}/{item_count}] {name} - segment "
                          f"{item['segments_done']}/{total} ({len(inflight)} in progress)")
        yield emit(f"[{item['index'] + 1}/{item_count}] {name}: segment {seg_idx + 1} done "
                   f"(worker {wid}, {extra:.0f}s) - {item['segments_done']}/{total} saved",
                   current_item=item)
    return None


def _process_job(job_id, prompt, emo_control_method, emo_ref_path, emo_weight,
                  vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                  emo_text, emo_random, max_text_tokens_per_segment, advanced_args, progress,
                  version_args=None):
    """Generator shared by gen_batch (fresh upload) and gen_batch_resume (an
    existing job directory): processes every not-yet-done item segment by
    segment, persisting the manifest after each segment so pause/stop/resume
    -- including resuming after a full service restart -- never redoes
    already-completed work."""
    os.makedirs("outputs", exist_ok=True)
    manifest = load_manifest(job_id)
    items = manifest["items"]
    item_count = len(items)
    log_lines = []
    last_audio = None

    # Rolling average of the last N segments' wall-clock durations, used to
    # project both a per-file and a whole-batch ETA. Capped so the estimate
    # adapts if generation speed changes partway through a long batch.
    batch_start_time = time.time()
    seg_durations = []
    SEG_DURATION_WINDOW = 100  # averages everything since start until 100 segments, then the last 100

    def remaining_segments():
        return sum(it["segments_total"] - it["segments_done"] for it in items
                   if it["status"] not in ("done", "failed"))

    def eta_text(current_item=None):
        """What batch_status_text needs to show a live countdown."""
        avg = sum(seg_durations) / len(seg_durations) if seg_durations else None
        left = remaining_segments()
        in_file = current_item["segments_total"] - current_item["segments_done"] if current_item else None
        return {"at": time.time(), "started": batch_start_time, "left": left,
                "file": avg * in_file if avg and in_file is not None else None,
                "total": avg * left if avg else None}

    def table():
        current = next((it for it in items if it["status"] not in ("done", "failed")), None)
        return [[it["index"] + 1, it["original_name"],
                 f"{it['segments_done']}/{it['segments_total']} segments" if it is current else
                 "waiting" if it["status"] not in ("done", "failed") else it["status"],
                 it.get("error") or it["output_path"]] for it in items]

    def emit(status_line=None, current_item=None):
        if status_line:
            log_lines.append(status_line)
            del log_lines[:-BATCH_LOG_LINES]
            log_batch(f"[batch {job_id}] {status_line}")
        # a whole book is ~1 GB of WAV, enough to crash the page: only preview short results
        preview = last_audio if last_audio and os.path.getsize(last_audio) < 50 * 1024 * 1024 else None
        return (gr.update(value=preview, visible=preview is not None),
                "\n".join(log_lines),
                eta_text(current_item),
                gr.update(value=table()))

    job_version = manifest.get("model_version", "2")
    if job_version != cmd_args.version:
        yield emit(f"This batch was started with IndexTTS-{job_version}, but IndexTTS-{cmd_args.version} is "
                   f"loaded. Resume it with the same version (switching mid-book would change the voice).")
        return

    manifest["control"]["status"] = "running"
    save_manifest(job_id, manifest)

    for item in items:
        if item["status"] in ("done", "failed"):
            continue  # failed items are skipped; start a fresh batch to retry them

        if BATCH_CONTROL["stop_requested"]:
            manifest["control"]["status"] = "stopped"
            save_manifest(job_id, manifest)
            done = sum(1 for it in items if it["status"] == "done")
            yield emit(f"Batch stopped by user. {done}/{item_count} files done.", current_item=item)
            return

        name = item["original_name"]
        try:
            segments = load_item_segments(job_id, item, max_text_tokens_per_segment)

            if item["segments_total"] == 0 or (item["segments_done"] == 0
                                               and len(segments) != item["segments_total"]):
                # nothing synthesized yet, so a changed count is harmless
                # (e.g. jobs created before segment caching existed)
                item["segments_total"] = len(segments)
                item["status"] = "in_progress"
                save_manifest(job_id, manifest)
            elif len(segments) != item["segments_total"]:
                raise RuntimeError(
                    "Segment count changed since this job was started (expected "
                    f"{item['segments_total']}, got {len(segments)}); keep 'Max tokens per "
                    "generation segment' unchanged when resuming a job, or start a fresh batch.")

            sdir = segment_dir(job_id, item)
            os.makedirs(sdir, exist_ok=True)
            seg_paths = [segment_path(job_id, item, i) for i in range(item["segments_total"])]

            paused_logged = False
            if int(BATCH_CONTROL.get("parallel_workers", 1)) > 1:
                outcome = yield from _run_item_parallel(
                    job_id, manifest, item, item_count, segments, seg_paths, prompt,
                    build_infer_kwargs(emo_control_method, emo_ref_path, emo_weight,
                                       vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                                       emo_text, emo_random, max_text_tokens_per_segment, advanced_args,
                                       version_args=version_args),
                    seg_durations, SEG_DURATION_WINDOW, emit, progress)
                if outcome == "stopped":
                    return
            while item["segments_done"] < item["segments_total"]:
                if BATCH_CONTROL["stop_requested"]:
                    manifest["control"]["status"] = "stopped"
                    save_manifest(job_id, manifest)
                    yield emit(f"Batch stopped by user during '{name}' "
                               f"({item['segments_done']}/{item['segments_total']} segments done).",
                               current_item=item)
                    return
                if BATCH_CONTROL["pause_requested"]:
                    if not paused_logged:
                        yield emit(f"Paused during '{name}' "
                                   f"({item['segments_done']}/{item['segments_total']} segments done).",
                                   current_item=item)
                        paused_logged = True
                    time.sleep(0.5)
                    continue
                paused_logged = False

                seg_idx = item["segments_done"]
                seg_text = ''.join(segments[seg_idx])
                seg_progress = BatchProgress(progress, item["index"], item_count,
                                              seg_idx, item["segments_total"], name)
                seg_start_time = time.time()
                run_one_inference(prompt, seg_text, seg_paths[seg_idx], emo_control_method, emo_ref_path,
                                   emo_weight, vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                                   emo_text, emo_random, max_text_tokens_per_segment, advanced_args,
                                   progress_callable=seg_progress, version_args=version_args)
                seg_durations.append(time.time() - seg_start_time)
                del seg_durations[:-SEG_DURATION_WINDOW]
                if not os.path.exists(seg_paths[seg_idx]):
                    raise RuntimeError(f"Inference produced no audio for segment {seg_idx + 1}")
                item["segments_done"] += 1
                save_manifest(job_id, manifest)
                yield emit(f"[{item['index'] + 1}/{item_count}] {name}: "
                           f"segment {item['segments_done']}/{item['segments_total']} done",
                           current_item=item)

            # all segments complete: stitch them together exactly as infer_v2.py
            # does internally for a whole-file call, using its own public helper.
            # normalize=False + .float() keeps the same int16-range float scale that
            # infer_v2.py's own wav tensors use internally (NOT the -1..1 range that
            # torchaudio.load() normalizes to by default), so the final int16 cast
            # below reproduces the original samples instead of near-silence.
            wav_tensors = [torchaudio.load(p, normalize=False)[0].float() for p in seg_paths]
            wav_tensors = tts.insert_interval_silence(wav_tensors, sampling_rate=SEGMENT_SAMPLING_RATE,
                                                       interval_silence=SEGMENT_SILENCE_MS)
            final_wav = torch.cat(wav_tensors, dim=1)
            del wav_tensors
            torchaudio.save(item["output_path"], final_wav.type(torch.int16), SEGMENT_SAMPLING_RATE)
            del final_wav
            try:
                ch = write_chapters_sidecar(job_id, item, seg_paths)
                yield emit(f"[{item['index'] + 1}/{item_count}] {name}: saved {len(ch['chapters'])} chapter "
                           f"marker(s){' (estimated)' if ch['approximate'] else ''} for audiobook export",
                           current_item=item)
            except Exception as e:
                print(f">> could not save chapter markers for '{name}': {e}")
            shutil.rmtree(sdir, ignore_errors=True)

            item["status"] = "done"
            item["error"] = None
            last_audio = item["output_path"]
            save_manifest(job_id, manifest)
            yield emit(f"[{item['index'] + 1}/{item_count}] {name} -> {os.path.basename(item['output_path'])}  OK")
            auto_fmt = BATCH_CONTROL.get("auto_export", "off")
            if auto_fmt in ("m4b", "mp3"):
                start_auto_export(item["output_path"], auto_fmt)
                yield emit(f"[{item['index'] + 1}/{item_count}] {name}: exporting {auto_fmt.upper()} to "
                           f"{AUDIOBOOK_DIR} in the background; takes a few minutes, the console window "
                           f"prints '>> auto-export: Saved ...' when it's done")

        except Exception as e:
            item["status"] = "failed"
            item["error"] = str(e)
            save_manifest(job_id, manifest)
            log_batch(f"[batch {job_id}] error processing {name}: {e}")
            traceback.print_exc()
            yield emit(f"[{item['index'] + 1}/{item_count}] {name} -> Error: {e}")  # file failed; no per-file ETA to show

    succeeded = sum(1 for it in items if it["status"] == "done")
    manifest["control"]["status"] = "done"
    save_manifest(job_id, manifest)
    yield emit(f"Batch complete: {succeeded}/{item_count} succeeded.")


# A batch runs on its own server thread and only publishes its latest status;
# pages poll that status (poll_batch). Closing, refreshing or crashing the page
# therefore never affects a running batch.
_BATCH_LOCK = threading.Lock()
BATCH_LOG_LINES = 200  # shown on the page; the full log goes to outputs/batch.log
BATCH_RUN = {"thread": None, "update": None, "version": 0}


def log_batch(line):
    print(line)
    try:
        with open(os.path.join("outputs", "batch.log"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    except OSError:
        pass


def _publish_batch(update):
    with _BATCH_LOCK:
        if update != BATCH_RUN["update"]:
            BATCH_RUN["update"] = update
            BATCH_RUN["version"] += 1


def _run_batch(make_updates):
    try:
        for update in make_updates():
            _publish_batch(update)
    except BaseException as e:
        traceback.print_exc()
        msg = f"Batch ended unexpectedly: {e!r}. Finished segments are saved; resume it from the unfinished jobs list."
        log_batch(msg)
        last = BATCH_RUN["update"]
        _publish_batch((last[0], f"{last[1]}\n{msg}".strip(), msg, last[3]))


def launch_batch(make_updates, first_line):
    """Starts make_updates() (a generator of UI updates) in the background,
    unless a batch is already running or paused; then nothing is touched."""
    with _BATCH_LOCK:
        thread = BATCH_RUN["thread"]
        busy = thread is not None and thread.is_alive()
        if not busy:
            BATCH_CONTROL["pause_requested"] = False
            BATCH_CONTROL["stop_requested"] = False
            BATCH_RUN["update"] = (gr.update(value=None, visible=False), first_line, first_line, gr.update(value=[]))
            BATCH_RUN["version"] += 1
            BATCH_RUN["thread"] = threading.Thread(target=_run_batch, args=(make_updates,), daemon=True, name="batch")
            BATCH_RUN["thread"].start()
    if not busy:
        return True
    if BATCH_CONTROL["stop_requested"]:
        msg = "The current batch is still stopping. Wait for its current segment to finish, then try again."
    elif BATCH_CONTROL["pause_requested"]:
        msg = "A batch is paused. Press Resume to carry on with it, or Stop it before starting another."
    else:
        msg = "A batch is already running, so nothing new was started. Stop it first to start another."
    log_batch(f">> {msg}")
    gr.Warning(i18n(msg))
    return False


def batch_status_text(eta, alive):
    if isinstance(eta, str):
        return eta
    now = time.time()
    if not alive:
        return (f"Stopped, {eta['left']} segments left" if eta["left"] else "Finished") +             f" | took {format_duration(eta['at'] - eta['started'])}"
    paused = BATCH_CONTROL["pause_requested"]
    state = "Stopping" if BATCH_CONTROL["stop_requested"] else "Paused" if paused else "Running"
    since = 0 if paused else now - eta["at"]  # count down between finished segments
    parts = [state]
    if eta["total"] is None:
        parts.append("Estimating time remaining...")
    else:
        if eta["file"] is not None:
            parts.append(f"This file: {format_duration(max(0, eta['file'] - since))}")
        parts.append(f"Total batch: {format_duration(max(0, eta['total'] - since))}")
    parts.append(f"elapsed {format_duration(now - eta['started'])}")
    return " | ".join(parts)


def poll_batch(seen):
    """Timer tick: live status, plus whatever of the running (or last) batch
    this page hasn't shown yet."""
    with _BATCH_LOCK:
        update, version, thread = BATCH_RUN["update"], BATCH_RUN["version"], BATCH_RUN["thread"]
    if update is None:
        return [gr.skip()] * 5
    alive = thread is not None and thread.is_alive()
    key = f"{version} {alive}"
    status = batch_status_text(update[2], alive)
    if key == seen:
        return [gr.skip(), gr.skip(), status if alive else gr.skip(), gr.skip(), gr.skip()]
    return [update[0], update[1], status, update[3], key]


# The voice and settings of the last started batch, so a refreshed page (or a
# restarted server) has them filled in again. Stays on this computer.
BATCH_SETTINGS_DIR = os.path.join("outputs", "last_batch_settings")


def save_batch_settings(values):
    """values: the batch inputs after the first one, in order; [1] and [2] are audio files."""
    try:
        os.makedirs(BATCH_SETTINGS_DIR, exist_ok=True)
        values = list(values)
        for i, name in ((1, "voice"), (2, "emotion")):
            if values[i]:
                dst = os.path.join(BATCH_SETTINGS_DIR, name, os.path.basename(values[i]))
                if not (os.path.exists(dst) and os.path.samefile(dst, values[i])):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(values[i], dst)
                values[i] = dst
        values[0] = int(getattr(values[0], "value", values[0]))
        with open(os.path.join(BATCH_SETTINGS_DIR, "settings.json"), "w", encoding="utf-8") as f:
            json.dump(values, f, ensure_ascii=False)
    except Exception as e:  # a convenience; must never stop a batch
        print(f">> could not remember the batch settings: {e!r}")


def load_batch_settings(count):
    try:
        with open(os.path.join(BATCH_SETTINGS_DIR, "settings.json"), encoding="utf-8") as f:
            values = json.load(f)
        if len(values) != count:
            return [gr.skip()] * count
        for i in (1, 2):
            values[i] = gr.update(value=values[i]) if values[i] and os.path.exists(values[i]) else gr.skip()
        choices = EMO_CHOICES_OFFICIAL if values[0] < len(EMO_CHOICES_OFFICIAL) else EMO_CHOICES_EXPERIMENTAL
        values[0] = gr.update(choices=choices, value=choices[values[0]])
        return values
    except Exception:
        return [gr.skip()] * count


def gen_batch(files, emo_control_method, prompt, emo_ref_path, emo_weight,
              vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
              emo_text, emo_random, max_text_tokens_per_segment,
              lang_choice=None, duration_factor=1.0,
              *advanced_args):
    if not files:
        gr.Warning(i18n("请先上传至少一个文件。"))
        return
    if not prompt:
        gr.Warning(i18n("请先上传/录制音色参考音频。"))
        return

    def updates():
        job_id = create_job(files, max_text_tokens_per_segment)
        yield from _process_job(job_id, prompt, emo_control_method, emo_ref_path, emo_weight,
                                vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                                emo_text, emo_random, max_text_tokens_per_segment, advanced_args, None,
                                version_args=_version_args(lang_choice, duration_factor))

    if launch_batch(updates, f"Preparing {len(files)} file(s)..."):
        save_batch_settings([emo_control_method, prompt, emo_ref_path, emo_weight,
                             vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                             emo_text, emo_random, max_text_tokens_per_segment,
                             lang_choice, duration_factor, *advanced_args])


def gen_batch_resume(job_choice, emo_control_method, prompt, emo_ref_path, emo_weight,
                      vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                      emo_text, emo_random, max_text_tokens_per_segment,
                      lang_choice=None, duration_factor=1.0,
                      *advanced_args):
    job_id = job_id_from_choice(job_choice)
    if not job_id:
        gr.Warning(i18n("请先选择要恢复的任务。"))
        return
    if not prompt:
        gr.Warning(i18n("请先上传/录制音色参考音频。"))
        return

    def updates():
        yield from _process_job(job_id, prompt, emo_control_method, emo_ref_path, emo_weight,
                                vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                                emo_text, emo_random, max_text_tokens_per_segment, advanced_args, None,
                                version_args=_version_args(lang_choice, duration_factor))

    if launch_batch(updates, f"Resuming {job_id}..."):
        save_batch_settings([emo_control_method, prompt, emo_ref_path, emo_weight,
                             vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                             emo_text, emo_random, max_text_tokens_per_segment,
                             lang_choice, duration_factor, *advanced_args])


def on_batch_pause_click():
    BATCH_CONTROL["pause_requested"] = True
    gr.Info(i18n("已请求暂停，将在当前分段完成后暂停。"))


def on_batch_resume_click():
    BATCH_CONTROL["pause_requested"] = False


def on_batch_stop_click():
    BATCH_CONTROL["stop_requested"] = True
    gr.Info(i18n("已请求停止，将在当前分段完成后停止。"))


def refresh_job_choices():
    return gr.update(choices=list_incomplete_jobs())


with gr.Blocks(
    title=f"IndexTTS-{cmd_args.version} Demo",
    css="""
        /* Make the voice reference audio upload area more compact. */
        #prompt_audio_compact .audio-container,
        #prompt_audio_compact .upload-container {
            min-height: 110px !important;
        }
        #prompt_audio_compact .empty {
            min-height: 80px !important;
        }

        /* Modal overlay for saving presets. */
        .preset-modal-overlay {
            position: fixed !important;
            top: 0 !important;
            left: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            background: rgba(0, 0, 0, 0.5) !important;
            z-index: 1000 !important;
            display: flex !important;
            justify-content: center !important;
            align-items: center !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        .preset-modal-overlay > .column-wrap,
        .preset-modal-overlay > div {
            width: auto !important;
            height: auto !important;
        }
        .preset-modal-content {
            background: var(--body-background-fill) !important;
            padding: 24px !important;
            border-radius: 12px !important;
            width: 90vw !important;
            max-width: 560px !important;
            max-height: 80vh !important;
            overflow-y: auto !important;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2) !important;
        }
        .preset-modal-content > .column-wrap,
        .preset-modal-content > div {
            gap: 16px !important;
        }
    """,
) as demo:
    mutex = threading.Lock()
    arxiv_id = "2601.03888" if IS_V25 else "2506.21619"
    gr.HTML(f'''
       <h2 style="text-align:center">IndexTTS-{cmd_args.version}</h2>
   <p align="center">
   <a href='https://arxiv.org/abs/{arxiv_id}'><img src='https://img.shields.io/badge/ArXiv-{arxiv_id}-red'></a>
   </p>
       ''')

    with gr.Tab(i18n("音频生成")):
        os.makedirs("prompts", exist_ok=True)

        # Voice reference section: upload audio OR load from preset
        gr.Markdown(f"### {i18n('音色参考音频')}")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                prompt_audio = gr.Audio(
                    label="",
                    key="prompt_audio",
                    sources=["upload", "microphone"],
                    type="filepath",
                    elem_classes=["compact-audio"],
                    elem_id="prompt_audio_compact",
                )
                save_preset_btn = gr.Button(
                    i18n("保存为预设"), interactive=False
                )

            with gr.Column(scale=1):
                _has_presets = bool(list_presets())
                load_preset_dropdown = gr.Dropdown(
                    choices=[""] + list_presets(),
                    value="",
                    label=i18n("从预设加载"),
                    info=i18n("从预设加载音色和参数"),
                    allow_custom_value=False,
                    interactive=_has_presets,
                )

        # Text input and generation section
        gr.Markdown(f"### {i18n('文本')}")
        with gr.Row(equal_height=False):
            with gr.Column(scale=2):
                file_input = gr.File(label=i18n("上传文件 (.txt, .pdf, .epub)"),
                                     file_types=[".txt", ".pdf", ".epub"], key="file_input")
                input_text_single = gr.TextArea(
                    label="",
                    key="input_text_single",
                    placeholder=i18n("请输入目标文本"),
                    info=f"{i18n('当前模型版本')}{tts.model_version or '1.0'}",
                    lines=5,
                )
                if IS_V25:
                    lang_dropdown = gr.Dropdown(
                        choices=["ZH", "EN", "JA", "AR", "ES"],
                        value="EN",
                        label=i18n("语言"),
                    )
                else:
                    lang_dropdown = gr.State(value=None)
                if IS_V25:
                    duration_factor = gr.Slider(
                        label=i18n("时长系数"), minimum=0.5, maximum=2.0, value=1.0, step=0.01,
                        info=f'{i18n("快")} ← — {i18n("不变")} — → {i18n("慢")}',
                        key="duration_factor",
                    )
                else:
                    # Keep the shared callback input order stable without
                    # exposing a v2.5-only control in the v2 WebUI.
                    duration_factor = gr.State(value=1.0)
            with gr.Column(scale=1):
                gen_button = gr.Button(
                    i18n("生成语音"), key="gen_button", interactive=True
                )
                output_audio = gr.Audio(
                    label=i18n("生成结果"), visible=True, key="output_audio"
                )

        with gr.Row():
            experimental_checkbox = gr.Checkbox(label=i18n("显示实验功能"), value=False)
            _has_glossary = not IS_V25 and hasattr(tts, 'normalizer')
            glossary_checkbox = gr.Checkbox(label=i18n("开启术语词汇读音"), value=tts.normalizer.enable_glossary if _has_glossary else False, visible=_has_glossary)
        with gr.Accordion(i18n("功能设置")):
            # 情感控制选项部分
            with gr.Row():
                emo_control_method = gr.Radio(
                    choices=EMO_CHOICES_OFFICIAL,
                    type="index",
                    value=EMO_CHOICES_OFFICIAL[0],label=i18n("情感控制方式"))
                # we MUST have an extra, INVISIBLE list of *all* emotion control
                # methods so that gr.Dataset() can fetch ALL control mode labels!
                # otherwise, the gr.Dataset()'s experimental labels would be empty!
                emo_control_method_all = gr.Radio(
                    choices=EMO_CHOICES_ALL,
                    type="index",
                    value=EMO_CHOICES_ALL[0], label=i18n("情感控制方式"),
                    visible=False)  # do not render
        # 情感参考音频部分
        with gr.Group(visible=False) as emotion_reference_group:
            with gr.Row():
                emo_upload = gr.Audio(label=i18n("上传情感参考音频"), type="filepath")

        # 情感随机采样
        with gr.Row(visible=False) as emotion_randomize_group:
            emo_random = gr.Checkbox(label=i18n("情感随机采样"), value=False)

        # 情感向量控制部分
        with gr.Group(visible=False) as emotion_vector_group:
            with gr.Row():
                with gr.Column():
                    vec1 = gr.Slider(label=i18n("喜"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)
                    vec2 = gr.Slider(label=i18n("怒"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)
                    vec3 = gr.Slider(label=i18n("哀"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)
                    vec4 = gr.Slider(label=i18n("惧"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)
                with gr.Column():
                    vec5 = gr.Slider(label=i18n("厌恶"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)
                    vec6 = gr.Slider(label=i18n("低落"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)
                    vec7 = gr.Slider(label=i18n("惊喜"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)
                    vec8 = gr.Slider(label=i18n("平静"), minimum=0.0, maximum=1.0, value=0.0, step=0.05)

        with gr.Group(visible=False) as emo_text_group:
            create_experimental_warning_message()
            with gr.Row():
                emo_text = gr.Textbox(label=i18n("情感描述文本"),
                                      placeholder=i18n("请输入情绪描述（或留空以自动使用目标文本作为情绪描述）"),
                                      value="",
                                      info=i18n("例如：委屈巴巴、危险在悄悄逼近"))

        with gr.Row(visible=False) as emo_weight_group:
            emo_weight = gr.Slider(label=i18n("情感权重"), minimum=0.0, maximum=1.0, value=0.65, step=0.01)

        # 术语词汇表管理
        with gr.Accordion(i18n("自定义术语词汇读音"), open=False, visible=_has_glossary and tts.normalizer.enable_glossary) as glossary_accordion:
            gr.Markdown(i18n("自定义个别专业术语的读音"))
            with gr.Row():
                with gr.Column(scale=1):
                    glossary_term = gr.Textbox(
                        label=i18n("术语"),
                        placeholder="IndexTTS2",
                    )
                    glossary_reading_zh = gr.Textbox(
                        label=i18n("中文读法"),
                        placeholder="Index T-T-S 二",
                    )
                    glossary_reading_en = gr.Textbox(
                        label=i18n("英文读法"),
                        placeholder="Index T-T-S two",
                    )
                    btn_add_term = gr.Button(i18n("添加术语"), scale=1)
                with gr.Column(scale=2):
                    glossary_table = gr.Markdown(
                        value=format_glossary_markdown()
                    )

        with gr.Accordion(i18n("高级生成参数设置"), open=False, visible=True) as advanced_settings_group:
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown(f"**{i18n('GPT2 采样设置')}** _{i18n('参数会影响音频多样性和生成速度详见')} [Generation strategies](https://huggingface.co/docs/transformers/main/en/generation_strategies)._")
                    with gr.Row():
                        do_sample = gr.Checkbox(label="do_sample", value=True, info=i18n("是否进行采样"))
                        temperature = gr.Slider(label="temperature", minimum=0.1, maximum=2.0, value=0.8, step=0.1)
                    with gr.Row():
                        top_p = gr.Slider(label="top_p", minimum=0.0, maximum=1.0, value=0.8, step=0.01)
                        top_k = gr.Slider(label="top_k", minimum=0, maximum=100, value=30, step=1)
                        num_beams = gr.Slider(label="num_beams", value=3, minimum=1, maximum=10, step=1)
                    with gr.Row():
                        repetition_penalty = gr.Number(label="repetition_penalty", precision=None, value=10.0, minimum=0.1, maximum=20.0, step=0.1)
                        length_penalty = gr.Number(label="length_penalty", precision=None, value=0.0, minimum=-2.0, maximum=2.0, step=0.1)
                    max_mel_tokens = gr.Slider(label="max_mel_tokens", value=1500, minimum=50, maximum=tts.cfg.gpt.max_mel_tokens, step=10, info=i18n("生成Token最大数量，过小导致音频被截断"), key="max_mel_tokens")
                    # with gr.Row():
                    #     typical_sampling = gr.Checkbox(label="typical_sampling", value=False, info="不建议使用")
                    #     typical_mass = gr.Slider(label="typical_mass", value=0.9, minimum=0.0, maximum=1.0, step=0.1)
                with gr.Column(scale=2):
                    gr.Markdown(f'**{i18n("分句设置")}** _{i18n("参数会影响音频质量和生成速度")}_')
                    with gr.Row():
                        initial_value = max(20, min(tts.cfg.gpt.max_text_tokens, cmd_args.gui_seg_tokens))
                        max_text_tokens_per_segment = gr.Slider(
                            label=i18n("分句最大Token数"), value=initial_value, minimum=20, maximum=tts.cfg.gpt.max_text_tokens, step=2, key="max_text_tokens_per_segment",
                            info=i18n("建议80~200之间，值越大，分句越长；值越小，分句越碎；过小过大都可能导致音频质量不高"),
                        )
                    with gr.Accordion(i18n("预览分句结果"), open=True) as segments_settings:
                        segments_preview = gr.Dataframe(
                            headers=[i18n("序号"), i18n("分句内容"), i18n("Token数")],
                            key="segments_preview",
                            wrap=True,
                        )
            advanced_params = [
                do_sample, top_p, top_k, temperature,
                length_penalty, num_beams, repetition_penalty, max_mel_tokens,
                # typical_sampling, typical_mass,
            ]

        # we must use `gr.Dataset` to support dynamic UI rewrites, since `gr.Examples`
        # binds tightly to UI and always restores the initial state of all components,
        # such as the list of available choices in emo_control_method.
        # these components are NOT "connected". it just reads the column labels/available
        # states from them, so we MUST link to the "all options" versions of all components,
        # such as `emo_control_method_all` (to be able to see EXPERIMENTAL text labels)!
        example_components = [prompt_audio,
                        emo_control_method_all,  # important: support all mode labels!
                        input_text_single,
                        emo_upload,
                        emo_weight,
                        emo_text,
                        vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8]
        # v2.5: append the language column so ja/es/ar examples auto-select it
        if IS_V25:
            example_components.append(lang_dropdown)
        example_table = gr.Dataset(label="Examples",
            samples_per_page=20,
            samples=get_example_cases(include_experimental=False),
            type="values",
            components=example_components
        )

    with gr.Tab(i18n("批量处理")):
        gr.Markdown(i18n("批量处理将使用上方“音色参考音频”“情感控制”“高级生成参数”中当前配置的参数，依次处理下列所有文件。"))
        with gr.Row():
            batch_file_input = gr.File(label=i18n("上传多个文件 (.txt, .pdf, .epub)"),
                                        file_types=[".txt", ".pdf", ".epub"],
                                        file_count="multiple", key="batch_file_input")
            with gr.Column():
                batch_gen_button = gr.Button(i18n("开始批量生成"), key="batch_gen_button")
                with gr.Row():
                    batch_pause_button = gr.Button(i18n("暂停"), key="batch_pause_button")
                    batch_resume_button = gr.Button(i18n("继续"), key="batch_resume_button")
                    batch_stop_button = gr.Button(i18n("停止"), key="batch_stop_button")
                batch_auto_export = gr.Radio(
                    label=i18n("Auto-export each finished book"),
                    choices=[(i18n("Off"), "off"), (i18n("M4B with chapters"), "m4b"),
                             (i18n("MP3 per chapter"), "mp3")],
                    value=BATCH_CONTROL["auto_export"], key="batch_auto_export")
                batch_parallel = gr.Radio(
                    label=i18n("Parallel workers (experimental)"),
                    info=i18n("1 = normal. 2 = generate two segments at once to keep the GPU busy; same "
                              "quality, loads a second model copy (more VRAM, ~1 min to start)."),
                    choices=[(i18n("1 (off)"), 1), ("2", 2), ("3", 3)],
                    value=1, key="batch_parallel")
                batch_audio_preview = gr.Audio(label=i18n("最近生成预览"), key="batch_audio_preview")
        batch_eta = gr.Textbox(label=i18n("状态/预计剩余时间"), interactive=False, key="batch_eta")
        batch_log = gr.Textbox(label=i18n("批量处理日志"), lines=8, max_lines=20,
                                interactive=False, key="batch_log")
        batch_results_table = gr.Dataframe(
            headers=[i18n("序号"), i18n("文件名"), i18n("状态"), i18n("输出路径/错误信息")],
            key="batch_results_table", wrap=True)
        with gr.Accordion(i18n("恢复未完成的任务"), open=False):
            with gr.Row():
                batch_job_picker = gr.Dropdown(label=i18n("未完成的任务"),
                                                choices=list_incomplete_jobs(),
                                                key="batch_job_picker")
                batch_refresh_jobs_button = gr.Button(i18n("刷新列表"), key="batch_refresh_jobs_button")
                batch_resume_job_button = gr.Button(i18n("恢复此任务"), key="batch_resume_job_button")
        with gr.Accordion(i18n("Export audiobook (M4B / MP3 with chapters)"), open=False):
            gr.Markdown(i18n("Pick a finished book, choose chapters, and export either one **M4B** "
                             "audiobook with chapter markers or **one MP3 per chapter**. "
                             "Files are saved to `outputs/audiobooks`."))
            with gr.Row():
                export_book_picker = gr.Dropdown(label=i18n("Finished book"), choices=list_exportable_books(),
                                                 key="export_book_picker", scale=3)
                export_refresh_button = gr.Button(i18n("刷新列表"), key="export_refresh_button", scale=1)
            export_book_info = gr.Markdown("")
            export_chapters = gr.CheckboxGroup(label=i18n("Chapters"), choices=[], key="export_chapters")
            with gr.Row():
                export_select_all = gr.Button(i18n("Select all"), size="sm", key="export_select_all")
                export_select_none = gr.Button(i18n("Select none"), size="sm", key="export_select_none")
            with gr.Row():
                export_format = gr.Radio(label=i18n("Format"),
                                         choices=[(i18n("M4B audiobook (one file, chapter markers)"), "m4b"),
                                                  (i18n("MP3 – one file per chapter"), "mp3")],
                                         value="m4b", key="export_format")
                export_bitrate = gr.Dropdown(label=i18n("Bitrate (kbps)"), choices=[48, 64, 96, 128],
                                             value=64, key="export_bitrate")
                export_cover = gr.Image(label=i18n("Cover image (optional — replaces the book's own cover)"),
                                        type="filepath", sources=["upload"], height=180, key="export_cover")
            export_button = gr.Button(i18n("Export"), variant="primary", key="export_button")
            export_status = gr.Markdown("")
            export_files = gr.File(label=i18n("Exported files"), file_count="multiple", interactive=False,
                                   key="export_files")

    with gr.Tab(i18n("预设管理")):
        gr.Markdown(f"## {i18n('预设管理')}")

        with gr.Row():
            _has_presets = bool(list_presets())
            manage_preset_dropdown = gr.Dropdown(
                choices=[""] + list_presets(),
                value="",
                label=i18n("预设列表"),
                allow_custom_value=False,
                scale=2,
                interactive=_has_presets,
            )
            apply_preset_btn = gr.Button(i18n("应用"), scale=1)
            delete_preset_btn = gr.Button(i18n("删除"), scale=1, interactive=False)
            refresh_preset_btn = gr.Button(i18n("刷新"), scale=1)

        preset_details_markdown = gr.Markdown(
            value=i18n("请选择要管理的预设"),
        )

        with gr.Accordion(i18n("从当前状态创建"), open=False):
            with gr.Row():
                create_preset_name = gr.Textbox(
                    label=i18n("预设名称"),
                    placeholder=i18n("请输入预设名称"),
                    value="",
                    scale=2,
                )
                create_preset_btn = gr.Button(i18n("创建"), scale=1)

    # ---------------------------------------------------------------------------
    # Save Preset Modal (global overlay, placed after all tabs)
    # ---------------------------------------------------------------------------
    with gr.Column(
        visible=False,
        elem_classes=["preset-modal-overlay"],
    ) as save_preset_modal:
        with gr.Column(elem_classes=["preset-modal-content"]):
            gr.Markdown(f"### {i18n('保存预设')}")
            modal_preset_preview = gr.Markdown(
                label=i18n("预设预览"),
                value=i18n("预设预览"),
            )
            modal_preset_name = gr.Textbox(
                label=i18n("预设名称"),
                placeholder=i18n("请输入预设名称"),
                value="",
            )
            with gr.Row():
                modal_cancel_btn = gr.Button(i18n("取消"), scale=1)
                modal_confirm_btn = gr.Button(
                    i18n("确认"), scale=1, variant="primary"
                )

    def on_example_click(example):
        print(f"Example clicked: ({len(example)} values) = {example!r}")
        updates = [
            gr.update(value=example[0]),
            gr.update(value=example[1]),
            gr.update(value=example[2]),
            gr.update(value=example[3]),
            gr.update(value=example[4]),
            gr.update(value=example[5]),
            gr.update(value=example[6]),
            gr.update(value=example[7]),
            gr.update(value=example[8]),
            gr.update(value=example[9]),
            gr.update(value=example[10]),
            gr.update(value=example[11]),
            gr.update(value=example[12]),
            gr.update(value=example[13]),
        ]
        # v2.5: also restore the per-example language
        if IS_V25:
            updates.append(gr.update(value=example[14]))
        return updates

    # click() event works on both desktop and mobile UI
    example_outputs = [prompt_audio,
                                 emo_control_method,
                                 input_text_single,
                                 emo_upload,
                                 emo_weight,
                                 emo_text,
                                 vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8]
    if IS_V25:
        example_outputs.append(lang_dropdown)
    example_table.click(on_example_click,
                        inputs=[example_table],
                        outputs=example_outputs
    )

    def on_input_text_change(text, max_text_tokens_per_segment, lang_choice):
        if text and len(text) > 0:
            if IS_V25:
                lang_prefix = f'<|{(lang_choice or "ZH").lower()}|> '
                segments = tts.split_text_by_tokens(
                    text,
                    int(max_text_tokens_per_segment),
                    lang_prefix,
                )
                data = []
                for i, segment_str in enumerate(segments):
                    tokens_count = len(tts.tokenizer.encode(
                        lang_prefix + segment_str,
                        allowed_special='all',
                    ))
                    data.append([i, segment_str, tokens_count])
            else:
                text_tokens_list = tokenize_long_text(text)
                segments = tts.tokenizer.split_segments(text_tokens_list, max_text_tokens_per_segment=int(max_text_tokens_per_segment))
                data = []
                for i, s in enumerate(segments):
                    segment_str = ''.join(s)
                    tokens_count = len(s)
                    data.append([i, segment_str, tokens_count])
            return {
                segments_preview: gr.update(value=data, visible=True, type="array"),
            }
        else:
            df = pd.DataFrame([], columns=[i18n("序号"), i18n("分句内容"), i18n("Token数")])
            return {
                segments_preview: gr.update(value=df),
            }

    # 术语词汇表事件处理函数
    def on_add_glossary_term(term, reading_zh, reading_en):
        """添加术语到词汇表并自动保存"""
        if IS_V25 or not hasattr(tts, 'normalizer'):
            return gr.update()
        term = term.rstrip()
        reading_zh = reading_zh.rstrip()
        reading_en = reading_en.rstrip()

        if not term:
            gr.Warning(i18n("请输入术语"))
            return gr.update()
            
        if not reading_zh and not reading_en:
            gr.Warning(i18n("请至少输入一种读法"))
            return gr.update()
        

        # 构建读法数据
        if reading_zh and reading_en:
            reading = {"zh": reading_zh, "en": reading_en}
        elif reading_zh:
            reading = {"zh": reading_zh}
        elif reading_en:
            reading = {"en": reading_en}
        else:
            reading = reading_zh or reading_en

        # 添加到词汇表
        tts.normalizer.term_glossary[term] = reading

        # 自动保存到文件
        try:
            tts.normalizer.save_glossary_to_yaml(tts.glossary_path)
            gr.Info(i18n("词汇表已更新"), duration=1)
        except Exception as e:
            gr.Error(i18n("保存词汇表时出错"))
            print(f"Error details: {e}")
            return gr.update()

        # 更新Markdown表格
        return gr.update(value=format_glossary_markdown())
        

    def on_method_change(emo_control_method):
        if emo_control_method == 1:  # emotion reference audio
            return (gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=True)
                    )
        elif emo_control_method == 2:  # emotion vectors
            return (gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=True)
                    )
        elif emo_control_method == 3:  # emotion text description
            return (gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(visible=True),
                    gr.update(visible=True)
                    )
        else:  # 0: same as speaker voice
            return (gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False)
                    )

    emo_control_method.change(on_method_change,
        inputs=[emo_control_method],
        outputs=[emotion_reference_group,
                 emotion_randomize_group,
                 emotion_vector_group,
                 emo_text_group,
                 emo_weight_group]
    )

    def on_experimental_change(is_experimental, current_mode_index):
        # 切换情感控制选项
        new_choices = EMO_CHOICES_EXPERIMENTAL if is_experimental else EMO_CHOICES_OFFICIAL
        # if their current mode selection doesn't exist in new choices, reset to 0.
        # we don't verify that OLD index means the same in NEW list, since we KNOW it does.
        new_index = current_mode_index if current_mode_index < len(new_choices) else 0

        return (
            gr.update(choices=new_choices, value=new_choices[new_index]),
            gr.update(samples=get_example_cases(include_experimental=is_experimental)),
        )

    experimental_checkbox.change(
        on_experimental_change,
        inputs=[experimental_checkbox, emo_control_method],
        outputs=[emo_control_method, example_table]
    )

    def on_glossary_checkbox_change(is_enabled):
        """控制术语词汇表的可见性"""
        if IS_V25 or not hasattr(tts, 'normalizer'):
            return gr.update(visible=False)
        tts.normalizer.enable_glossary = is_enabled
        return gr.update(visible=is_enabled)

    glossary_checkbox.change(
        on_glossary_checkbox_change,
        inputs=[glossary_checkbox],
        outputs=[glossary_accordion]
    )

    input_text_single.change(
        on_input_text_change,
        inputs=[input_text_single, max_text_tokens_per_segment, lang_dropdown],
        outputs=[segments_preview]
    )

    max_text_tokens_per_segment.change(
        on_input_text_change,
        inputs=[input_text_single, max_text_tokens_per_segment, lang_dropdown],
        outputs=[segments_preview]
    )

    if IS_V25:
        lang_dropdown.change(
            on_input_text_change,
            inputs=[input_text_single, max_text_tokens_per_segment, lang_dropdown],
            outputs=[segments_preview]
        )

    prompt_audio.upload(update_prompt_audio,
                         inputs=[],
                         outputs=[gen_button])

    prompt_audio.change(
        update_save_preset_button,
        inputs=[prompt_audio],
        outputs=[save_preset_btn]
    )

    def on_demo_load():
        """页面加载时重新加载glossary数据并刷新预设列表"""
        if IS_V25 or not hasattr(tts, 'normalizer'):
            return (gr.update(), *refresh_preset_choices())
        try:
            tts.normalizer.load_glossary_from_yaml(tts.glossary_path)
        except Exception as e:
            gr.Error(i18n("加载词汇表时出错"))
            print(f"Failed to reload glossary on page load: {e}")
        return (gr.update(value=format_glossary_markdown()),
                *refresh_preset_choices())

    # 术语词汇表事件绑定
    btn_add_term.click(
        on_add_glossary_term,
        inputs=[glossary_term, glossary_reading_zh, glossary_reading_en],
        outputs=[glossary_table]
    )

    # 页面加载时重新加载glossary并刷新预设列表
    demo.load(
        on_demo_load,
        inputs=[],
        outputs=[glossary_table, load_preset_dropdown, manage_preset_dropdown]
    )

    # Preset event bindings
    _preset_load_outputs = [
        experimental_checkbox,
        emo_control_method,
        prompt_audio,
        emo_upload,
        emo_weight,
        vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
        emo_text,
        emo_random,
        do_sample,
        top_p,
        top_k,
        temperature,
        length_penalty,
        num_beams,
        repetition_penalty,
        max_mel_tokens,
        max_text_tokens_per_segment,
    ]
    _preset_save_inputs = [
        prompt_audio,
        emo_control_method,
        emo_upload,
        emo_weight,
        vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
        emo_text,
        emo_random,
        do_sample,
        top_p,
        top_k,
        temperature,
        length_penalty,
        num_beams,
        repetition_penalty,
        max_mel_tokens,
        max_text_tokens_per_segment,
    ]

    # Audio generation tab: load from preset on dropdown change
    load_preset_dropdown.change(
        on_preset_load,
        inputs=[load_preset_dropdown],
        outputs=_preset_load_outputs,
    )

    # Audio generation tab: save current state as preset (opens modal)
    save_preset_btn.click(
        open_save_preset_modal,
        inputs=_preset_save_inputs,
        outputs=[save_preset_modal, modal_preset_preview, modal_preset_name],
    )

    # Save preset modal: confirm
    modal_confirm_btn.click(
        confirm_save_preset_from_modal,
        inputs=[modal_preset_name] + _preset_save_inputs,
        outputs=[save_preset_modal, load_preset_dropdown, manage_preset_dropdown],
    )

    # Save preset modal: cancel
    modal_cancel_btn.click(
        close_save_preset_modal,
        inputs=[],
        outputs=[save_preset_modal],
    )

    # Preset management tab: view details
    manage_preset_dropdown.change(
        format_preset_details,
        inputs=[manage_preset_dropdown],
        outputs=[preset_details_markdown],
    )

    # Preset management tab: enable/disable delete button
    manage_preset_dropdown.change(
        update_delete_preset_button,
        inputs=[manage_preset_dropdown],
        outputs=[delete_preset_btn],
    )

    # Preset management tab: apply preset to audio generation tab
    apply_preset_btn.click(
        on_preset_load,
        inputs=[manage_preset_dropdown],
        outputs=_preset_load_outputs,
    )

    # Preset management tab: delete preset
    delete_preset_btn.click(
        on_preset_delete,
        inputs=[manage_preset_dropdown],
        outputs=[load_preset_dropdown, manage_preset_dropdown],
    )

    # Preset management tab: refresh list
    refresh_preset_btn.click(
        refresh_preset_choices,
        inputs=[],
        outputs=[load_preset_dropdown, manage_preset_dropdown],
    )

    # Preset management tab: create from current state
    create_preset_btn.click(
        on_preset_save,
        inputs=[create_preset_name] + _preset_save_inputs,
        outputs=[load_preset_dropdown, manage_preset_dropdown],
    )

    gen_button.click(gen_single,
                     inputs=[emo_control_method,prompt_audio, input_text_single,
                            lang_dropdown,
                            emo_upload, emo_weight,
                            vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                             emo_text,emo_random,
                             max_text_tokens_per_segment,
                             duration_factor,
                             *advanced_params,
                     ],
                     outputs=[output_audio])

    # ADD THIS NEW BLOCK:
    file_input.change(
        load_text_from_file,
        inputs=[file_input],
        outputs=[input_text_single]
    )
    # END OF NEW BLOCK

    batch_gen_button.click(
        gen_batch,
        inputs=[batch_file_input, emo_control_method, prompt_audio, emo_upload, emo_weight,
                vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                emo_text, emo_random, max_text_tokens_per_segment,
                lang_dropdown, duration_factor,
                *advanced_params],
        outputs=[],  # starts it in the background; batch_timer shows the progress
    ).then(refresh_job_choices, inputs=[], outputs=[batch_job_picker])

    batch_seen = gr.State("")  # last status this page has shown
    batch_timer = gr.Timer(2)
    batch_timer.tick(poll_batch, inputs=[batch_seen],
                     outputs=[batch_audio_preview, batch_log, batch_eta, batch_results_table, batch_seen],
                     show_progress="hidden", concurrency_limit=None)

    # a freshly opened page shows the server's real settings, not the defaults
    demo.load(lambda: (BATCH_CONTROL["auto_export"], BATCH_CONTROL["parallel_workers"], refresh_job_choices()),
              inputs=[], outputs=[batch_auto_export, batch_parallel, batch_job_picker])

    _batch_settings = [emo_control_method, prompt_audio, emo_upload, emo_weight,
                       vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                       emo_text, emo_random, max_text_tokens_per_segment,
                       lang_dropdown, duration_factor, *advanced_params]
    demo.load(lambda: load_batch_settings(len(_batch_settings)), inputs=[], outputs=_batch_settings)

    batch_pause_button.click(on_batch_pause_click, inputs=[], outputs=[])
    batch_resume_button.click(on_batch_resume_click, inputs=[], outputs=[])
    batch_stop_button.click(on_batch_stop_click, inputs=[], outputs=[])
    batch_refresh_jobs_button.click(refresh_job_choices, inputs=[], outputs=[batch_job_picker])

    def on_export_refresh():
        return gr.update(choices=list_exportable_books())

    def on_export_book_change(wav_path):
        if not wav_path or not os.path.exists(wav_path):
            return gr.update(choices=[], value=[]), ""
        book = load_book_chapters(wav_path)
        chapters = book["chapters"]
        choices = [(f"{i + 1:02d}. {c['title']}  ({_fmt_duration(c['end'] - c['start'])})", i)
                   for i, c in enumerate(chapters)]
        notes = [f"**{book.get('title', '')}** — {len(chapters)} chapter(s), {_fmt_duration(book['duration'])}"]
        if book.get("missing"):
            notes.append("No chapter info was saved for this file (it was made before chapter support), "
                         "so it exports as a single chapter.")
        elif book.get("approximate"):
            notes.append("Chapter positions for this book are estimated (accurate to about one segment).")
        if book.get("images_extracted"):
            n = sum(len(c.get("images", [])) for c in chapters)
            with_pics = sum(1 for c in chapters if c.get("images"))
            notes.append(f"Cover: {'found' if _existing(book.get('cover')) else 'none (you can upload one below)'}"
                         f" · {n} illustration(s) in {with_pics} chapter(s)")
        elif not book.get("missing"):
            notes.append("Cover and illustrations are looked up from the original book when you export.")
        return gr.update(choices=choices, value=list(range(len(chapters)))), "  \n".join(notes)

    def on_export_select_all(wav_path):
        if not wav_path or not os.path.exists(wav_path):
            return gr.update(value=[])
        return gr.update(value=list(range(len(load_book_chapters(wav_path)["chapters"]))))

    def on_export_click(wav_path, selected, fmt, bitrate, cover):
        if not wav_path:
            return "Pick a finished book first.", None
        try:
            files, msg = export_audiobook(wav_path, selected, fmt, bitrate, cover_override=cover)
            return msg, files
        except Exception as e:
            traceback.print_exc()
            return f"Export failed: {e}", None

    def on_auto_export_change(value):
        BATCH_CONTROL["auto_export"] = value  # read when each book finishes, so it can change mid-batch

    batch_auto_export.input(on_auto_export_change, inputs=[batch_auto_export], outputs=[])

    def on_parallel_change(value):
        n = int(value or 1)
        BATCH_CONTROL["parallel_workers"] = n
        if n > 1:
            get_worker_pool().ensure(n)  # start loading the extra model copies right away
            gr.Info(i18n(f"Parallel mode: {n} workers. Extra model copies are loading in the background; "
                         f"takes effect from the next book (or on resume)."))

    batch_parallel.input(on_parallel_change, inputs=[batch_parallel], outputs=[])
    export_refresh_button.click(on_export_refresh, inputs=[], outputs=[export_book_picker])
    export_book_picker.change(on_export_book_change, inputs=[export_book_picker],
                              outputs=[export_chapters, export_book_info])
    export_select_all.click(on_export_select_all, inputs=[export_book_picker], outputs=[export_chapters])
    export_select_none.click(lambda: gr.update(value=[]), inputs=[], outputs=[export_chapters])
    export_button.click(on_export_click,
                        inputs=[export_book_picker, export_chapters, export_format, export_bitrate, export_cover],
                        outputs=[export_status, export_files])

    batch_resume_job_button.click(
        gen_batch_resume,
        inputs=[batch_job_picker, emo_control_method, prompt_audio, emo_upload, emo_weight,
                vec1, vec2, vec3, vec4, vec5, vec6, vec7, vec8,
                emo_text, emo_random, max_text_tokens_per_segment,
                lang_dropdown, duration_factor,
                *advanced_params],
        outputs=[],
    ).then(refresh_job_choices, inputs=[], outputs=[batch_job_picker])


if __name__ == "__main__":
    demo.queue(20)
    demo.launch(server_name=cmd_args.host, server_port=cmd_args.port,share=cmd_args.share)
