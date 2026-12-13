# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JAX-backend port of a2a_file_to_file.py — works on Windows and Linux.

Differences from the MLX original:

* Uses ``MagentaRTJax`` (works on CPU, CUDA, TPU) instead of the
  Apple-only ``MagentaRTA2AMlxfn``.
* Input-audio conditioning is NOT supported via JAX (the MLX A2A wrapper
  is the only path that takes an input ``track``). The input file is
  therefore IGNORED — only the text prompt drives generation. This script
  is effectively a thin wrapper around ``scripts/windows/generate-windows.py``
  that picks the A2A model (``mrt3_base``).
* ``role`` is also ignored for the same reason.
* Output is written from the JAX backend's float ``Waveform`` via
  ``soundfile``, same as upstream.

Usage::

    python examples/python/a2a_file_to_file_jax.py \
        input.wav out.wav [prompt]

The first positional argument is accepted for CLI parity with the MLX
script but is unused; generation is text-only.
"""

import sys
import time

from magenta_rt import MagentaRTJax, audio
from magenta_rt.config import MUSICCOCA


def main(input_path: str, output_path: str, prompt: str = "flute") -> None:
    print(
        "[a2a_file_to_file_jax] Note: JAX A2A is text-only. "
        f"Input file {input_path!r} will be ignored; only the text prompt "
        f"{prompt!r} drives generation."
    )

    mrt = MagentaRTJax(
        size="mrt3_base",
        temperature=1.0,
        top_k=30,
        cfg_scales={"musiccoca": 1.4, "audio": 0.6},
    )
    embedding = mrt.embed_style(prompt, use_mapper=True)

    # 10 s by default — matches the upstream script's default duration.
    frames = 250
    t0 = time.time()
    wav, _state = mrt.generate(
        conditioning={MUSICCOCA.key: embedding},
        frames=frames,
    )
    elapsed = time.time() - t0
    wav.write(output_path)
    print(
        f"Wrote {wav.seconds:.1f}s to {output_path} "
        f"({frames/elapsed:.1f} steps/s, {1000*elapsed/frames:.1f} ms/step)"
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(
            "Usage: python a2a_file_to_file_jax.py input.wav output.wav [prompt]",
            file=sys.stderr,
        )
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "flute")
