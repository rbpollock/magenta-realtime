#!/usr/bin/env python
"""generate-windows.py — Path A: offline text-prompted music generation.

Uses the JAX backend. Runs anywhere Python + JAX can run
(CPU on Windows, CUDA if you installed a CUDA-enabled JAX wheel).

Examples:
  python generate-windows.py --prompt "disco funk" --duration 8 --output out.wav
  python generate-windows.py --prompt "ambient pads" --model mrt2_small --duration 4

Real-time streaming is not the goal here; this is offline rendering at 25
frames/s. Expect ~hundreds of ms/frame on CPU, tens of ms/frame on a recent
NVIDIA GPU.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make sure JAX prints a useful first line on Windows.
try:
    import jax  # noqa: F401
except Exception as e:  # pragma: no cover - surface clearly
    print(f"Failed to import jax: {e}", file=sys.stderr)
    print("Did you run setup-windows.ps1?", file=sys.stderr)
    raise

from magenta_rt import MagentaRTJax  # noqa: E402
from magenta_rt.config import MUSICCOCA  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prompt", default="disco funk",
                   help="Text style prompt (encoded by MusicCoCa).")
    p.add_argument("--model", default="mrt2_base",
                   choices=["mrt2_base", "mrt2_small", "mrt3_base"],
                   help="Model size. mrt3_base is A2A, text-only on JAX.")
    p.add_argument("--duration", type=float, default=4.0,
                   help="Duration in seconds (25 frames per second).")
    p.add_argument("--temperature", type=float, default=1.3)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--cfg-musiccoca", type=float, default=3.0)
    p.add_argument("--cfg-notes", type=float, default=1.0)
    p.add_argument("--output", type=Path,
                   default=Path("out.wav"),
                   help="Output WAV path (created/overwritten).")
    args = p.parse_args()

    # A2A model on JAX: cfg_scales uses audio, not notes/drums.
    use_a2a = args.model == "mrt3_base"
    cfg_scales = (
        {"musiccoca": args.cfg_musiccoca, "audio": 1.0}
        if use_a2a
        else {"musiccoca": args.cfg_musiccoca,
              "notes": args.cfg_notes,
              "drums": 1.0}
    )

    print(f"Loading model: {args.model} (JAX, offline)")
    print(f"  devices: {jax.devices()}")
    mrt = MagentaRTJax(
        size=args.model,
        temperature=args.temperature,
        top_k=args.top_k,
        cfg_scales=cfg_scales,
    )

    print(f"Embedding prompt: {args.prompt!r}")
    embedding = mrt.embed_style(args.prompt, use_mapper=True)

    frames = int(round(args.duration * 25))
    print(f"Generating {frames} frames ({args.duration}s)…")

    t0 = time.time()
    wav, _state = mrt.generate(
        conditioning={MUSICCOCA.key: embedding},
        frames=frames,
    )
    elapsed = time.time() - t0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    wav.write(str(args.output))

    print(f"  done in {elapsed:.1f}s  ({frames/elapsed:.1f} steps/s, "
          f"{1000*elapsed/frames:.1f} ms/step)")
    print(f"  target real-time: 25 steps/s, 40 ms/step")
    print(f"Wrote {args.output}  ({wav.seconds:.2f}s, "
          f"{wav.sample_rate} Hz, {wav.num_channels}ch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
