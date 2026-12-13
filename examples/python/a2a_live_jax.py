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

"""JAX-backend live-A2A stub.

The upstream ``a2a_live.py`` is built around ``MagentaRTA2AMlxfn``, which
is Apple-Silicon-only. The JAX backend does not implement real-time
streaming audio (no realtime_runner for JAX, no input-audio conditioning
in the JAX A2A code path), so this script cannot mirror it on Windows
or Linux.

For non-realtime, text-prompted generation on Windows, use
``scripts/windows/generate-windows.py`` instead.

If you need real-time A2A jamming, you must run the MLX original on an
Apple Silicon Mac:

    pip install "magenta-rt[mlx]"
    python examples/python/a2a_live.py --prompt bass --role bass
"""

import sys


def main() -> int:
    print(
        "a2a_live_jax: live audio-to-audio is only available with the MLX "
        "backend on Apple Silicon. Use scripts/windows/generate-windows.py "
        "for offline text-prompted generation.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
