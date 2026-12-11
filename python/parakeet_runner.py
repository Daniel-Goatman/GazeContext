#!/usr/bin/env python3
"""Minimal Parakeet-MLX transcription runner for GazeContext.

Loads a local `parakeet-tdt-0.6b-v3-mlx-4bit` HuggingFace snapshot (via `--model-dir`,
`GAZECONTEXT_MODEL_DIR`, or the standard `~/.cache/huggingface/hub` cache).

Modes:
  1. One-shot CLI:
     parakeet_runner.py --audio /path/to/file.wav
  2. Persistent JSONL stdin/stdout server (default when --audio is omitted):
     stdin:  {"id": "1", "cmd": "transcribe", "audio_path": "/tmp/chunk.wav", "offset": 0.0}
     stdout: {"id": "1", "ok": true, "text": "...", "segments": [{"start": 0.0, "end": 1.8, "text": "..."}]}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "8")

DEFAULT_CACHE_ROOT = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--animaslabs--parakeet-tdt-0.6b-v3-mlx-4bit"
    / "snapshots"
)


def resolve_model_dir(explicit_dir: str | None = None) -> Path:
    candidate = explicit_dir or os.environ.get("GAZECONTEXT_MODEL_DIR")
    if candidate:
        p = Path(candidate).expanduser().resolve()
        if (p / "config.json").exists():
            return p
        raise FileNotFoundError(f"config.json not found in {p}")

    if DEFAULT_CACHE_ROOT.exists():
        snapshots = sorted(
            [d for d in DEFAULT_CACHE_ROOT.iterdir() if d.is_dir() and (d / "config.json").exists()],
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        if snapshots:
            return snapshots[0]

    raise FileNotFoundError(
        f"No cached Parakeet MLX snapshot found under {DEFAULT_CACHE_ROOT}. "
        "Pass --model-dir with a local parakeet-tdt-0.6b-v3-mlx-4bit directory."
    )


def load_parakeet_model(model_dir: Path):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from parakeet_mlx.utils import from_config

    with open(model_dir / "config.json", "r", encoding="utf-8") as handle:
        config = json.load(handle)

    model = from_config(config)
    quantization = config.get("quantization")
    if quantization is not None:
        nn.quantize(
            model,
            bits=quantization["bits"],
            group_size=quantization["group_size"],
        )

    model.load_weights(str(model_dir / "model.safetensors"))
    if quantization is None:
        weights = [(name, value.astype(mx.bfloat16)) for name, value in tree_flatten(model.parameters())]
        model.update(tree_unflatten(weights))

    mx.eval(model.parameters())
    return model


def transcribe_file(model, audio_path: str, time_offset: float = 0.0) -> dict:
    t0 = time.perf_counter()
    result = model.transcribe(audio_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    segments = []
    for sent in getattr(result, "sentences", []) or []:
        text = (getattr(sent, "text", "") or "").strip()
        if not text:
            continue
        start = float(getattr(sent, "start", 0.0)) + time_offset
        end = float(getattr(sent, "end", start)) + time_offset
        segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})

    full_text = (getattr(result, "text", "") or "").strip()
    if not segments and full_text:
        segments.append({"start": round(time_offset, 3), "end": round(time_offset, 3), "text": full_text})

    return {
        "ok": True,
        "text": full_text,
        "segments": segments,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal Parakeet MLX transcription runner")
    parser.add_argument("--model-dir", type=str, default=None, help="Path to local Parakeet MLX snapshot")
    parser.add_argument("--audio", type=str, default=None, help="One-shot audio file path to transcribe")
    parser.add_argument("--offset", type=float, default=0.0, help="Session time offset in seconds")
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model_dir)
    t_load0 = time.perf_counter()
    model = load_parakeet_model(model_dir)
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

    if args.audio:
        out = transcribe_file(model, args.audio, time_offset=args.offset)
        out["load_ms"] = load_ms
        out["model_dir"] = str(model_dir)
        print(json.dumps(out), flush=True)
        return 0

    # Persistent JSONL server mode
    print(json.dumps({"event": "ready", "load_ms": load_ms, "model_dir": str(model_dir)}), flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            cmd = req.get("cmd", "transcribe")
            if cmd == "ping":
                print(json.dumps({"id": req_id, "ok": True, "pong": True}), flush=True)
            elif cmd == "quit":
                print(json.dumps({"id": req_id, "ok": True, "bye": True}), flush=True)
                break
            elif cmd == "transcribe":
                audio_path = req["audio_path"]
                offset = float(req.get("offset", 0.0))
                res = transcribe_file(model, audio_path, time_offset=offset)
                res["id"] = req_id
                print(json.dumps(res), flush=True)
            else:
                print(json.dumps({"id": req_id, "ok": False, "error": f"Unknown cmd: {cmd}"}), flush=True)
        except Exception as exc:
            print(json.dumps({"id": req_id, "ok": False, "error": str(exc)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
