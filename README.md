# IndexTTS Audiobook

**An unofficial fork of [IndexTTS](https://github.com/index-tts/index-tts) for turning whole books into audiobooks.**

The voice model and speech generation are entirely the work of the [IndexTTS team](https://github.com/index-tts/index-tts).
This fork only builds around them, so the web page can handle long books instead of short clips.

## What this fork adds

- **Whole books:** queue several `.pdf`, `.epub` or `.txt` files and leave them rendering.
- **Runs in the background:** closing, refreshing or crashing the page doesn't stop a render.
- **Pause, stop and resume:** even after restarting the server.
- **Audiobook files:** M4B with chapters, cover and illustrations, or one MP3 per chapter.
- **Fewer cut-off sentences:** text that is too long for the model is split and tried again.
- **Parallel workers (optional):** render two or three segments at once if your GPU has the memory.

## Install

You need [git](https://git-scm.com/downloads), [uv](https://docs.astral.sh/uv/getting-started/installation/),
[ffmpeg](https://ffmpeg.org/download.html) (for M4B/MP3) and, realistically, an NVIDIA GPU.

```bash
git clone https://github.com/Eshel19/index-tts-audiobook.git
cd index-tts-audiobook
uv sync --extra webui
uv run webui.py --fp16
```

The first start downloads the model. Then open <http://127.0.0.1:7860>.
For help with installation or the model itself, see the [original IndexTTS README](README_INDEXTTS.md).

## Make an audiobook

1. On **Speech Synthesis**, add a voice recording and choose the language.
2. On **Batch Processing**, add your books and press **Start Batch Generation**.
3. Finished audiobooks appear in `outputs/audiobooks`.

Naming a book like `My Series - Volume 1.pdf` sorts it into `My Series/Volume 1`.

Only clone voices you have permission to use.

## Credits and license

All credit for IndexTTS goes to its authors; please star and cite [their project](https://github.com/index-tts/index-tts).
This fork is not affiliated with or endorsed by them. It is distributed under, and anyone using it must follow, the
same [bilibili Model Use License Agreement](LICENSE). Please also read the [DISCLAIMER](DISCLAIMER).

> Any modifications made to the original model in this Derivative Work are not endorsed, warranted, or guaranteed by the original right-holder of the original model, and the original right-holder disclaims all liability related to this Derivative Work.
