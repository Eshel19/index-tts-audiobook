"""Extra synthesis worker for webui.py's parallel batch mode.

Runs as its own process with its own IndexTTS2 model copy, so two segments can
be generated at the same time without fighting over the Python GIL (the GPT
stage is bound by per-token Python/kernel-launch overhead, which leaves the GPU
partly idle -- a second process fills that idle time).

Protocol (multiprocessing.connection, localhost + authkey):
  worker -> webui : ("ready", worker_id)             once the model is loaded
  webui  -> worker: {"key", "prompt", "text", "out", "kwargs"}  one segment
  worker -> webui : ("done", worker_id, key, seconds) | ("error", worker_id, key, traceback)
  webui  -> worker: None                              shut down
"""
import argparse
import os
import sys
import time
import traceback
from multiprocessing.connection import Client


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker_id", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--version", type=str, default="2.5", choices=["2", "2.5"])
    parser.add_argument("--half", action="store_true", help="BF16 (2.5) / FP16 (2), as the webui uses")
    parser.add_argument("--qwen_emo", action="store_true")
    parser.add_argument("--deepspeed", action="store_true")
    parser.add_argument("--cuda_kernel", action="store_true")
    args = parser.parse_args()

    authkey = os.environ.get("INDEXTTS_WORKER_AUTHKEY", "").encode()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    sys.path.insert(0, os.path.join(here, "indextts"))

    conn = Client(("127.0.0.1", args.port), authkey=authkey)
    tag = f"[worker {args.worker_id}]"
    print(f"{tag} loading model...", flush=True)
    import torch
    kwargs = dict(model_dir=args.model_dir, cfg_path=os.path.join(args.model_dir, "config.yaml"),
                  use_deepspeed=args.deepspeed, use_cuda_kernel=args.cuda_kernel,
                  use_qwen_emo=args.qwen_emo)
    if args.version == "2.5":
        from indextts.infer_v2_5 import IndexTTS2
        kwargs["use_bf16"] = args.half and torch.cuda.is_bf16_supported()
    else:
        from indextts.infer_v2 import IndexTTS2
        kwargs["use_fp16"] = args.half
    tts = IndexTTS2(**kwargs)
    conn.send(("ready", args.worker_id))
    print(f"{tag} ready", flush=True)

    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):
            break  # webui went away
        if task is None:
            break
        start = time.time()
        try:
            tts.infer(spk_audio_prompt=task["prompt"], text=task["text"],
                      output_path=task["out"], **task["kwargs"])
            conn.send(("done", args.worker_id, task["key"], time.time() - start))
        except Exception:
            conn.send(("error", args.worker_id, task["key"], traceback.format_exc()))
    print(f"{tag} exiting", flush=True)


if __name__ == "__main__":
    main()
