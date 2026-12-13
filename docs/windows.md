# Running on Windows

Magenta RealTime's C++ engine and bundled apps are Apple-Silicon-only (MLX
on Metal, plus AppKit/AudioToolbox/CoreMIDI/WebKit in the host apps). The
``magenta-rt`` Python package, however, has a JAX backend that runs
anywhere Python + JAX runs — including Windows.

## What works on Windows

* Offline text-prompted generation via ``MagentaRTJax`` (CPU by default;
  optional CUDA wheel for NVIDIA GPUs).
* ``mrt models init`` + ``mrt checkpoints download`` from HuggingFace /
  GCS (the JAX path needs the raw ``.safetensors`` checkpoint, not the
  exported ``.mlxfn``).
* ``mrt jax generate`` and the small wrapper script
  ``scripts/windows/generate-windows.py``.

## What does NOT work on Windows

* ``MagentaRTMlx``, ``MagentaRTStdMlxfn``, ``MagentaRTA2AMlxfn`` — Apple
  Silicon only.
* Audio-to-audio with **input** audio conditioning — only the MLX A2A
  wrapper exposes it. The JAX A2A CLI flag (``--use-a2a``) accepts a
  model swap but its ``generate()`` still only takes text conditioning.
  ``examples/python/a2a_file_to_file_jax.py`` documents this in-place.
* Live A2A jamming — see ``examples/python/a2a_live_jax.py`` for the
  short refusal message.
* The C++ engine, the ``.app`` bundles, the AUv3 plugin, and the Max /
  Pd / SuperCollider externals — Objective-C++ on Apple frameworks.
* Real-time streaming — by architecture, Apple Silicon only.

## One-time setup (Windows 11, PowerShell)

```powershell
cd path\to\magenta-realtime
powershell -ExecutionPolicy Bypass -File .\scripts\windows\setup-windows.ps1
```

The script:

1. Confirms Python 3.12 via the ``py`` launcher.
2. Creates ``.venv`` next to the script.
3. Installs ``magenta-rt[jax]`` and upgrades pip.
4. Sets ``MAGENTA_HOME`` to ``%USERPROFILE%\Magenta\magenta-rt-v3``
   (overrides the upstream default of ``~/Documents/Magenta/...``).
5. Downloads shared resources (``mrt models init``) and the
   ``mrt2_base.safetensors`` checkpoint via ``mrt checkpoints download``.
6. Prints the JAX device list.

Re-running is safe — already-present files are skipped.

## Generate

```powershell
.\.venv\Scripts\python.exe .\scripts\windows\generate-windows.py ^
    --prompt "ambient pads with sub bass" --duration 8 --output out.wav
```

Run with ``--help`` for the full flag list. The A2A model is also
reachable:

```powershell
.\.venv\Scripts\python.exe .\examples\python\a2a_file_to_file_jax.py ^
    ignored.wav out.wav "flute"
```

(``ignored.wav`` is a placeholder; the JAX path doesn't take input
audio — see ``examples/python/a2a_file_to_file_jax.py`` for details.)

## Optional: NVIDIA acceleration

```powershell
.\.venv\Scripts\pip.exe install --upgrade "jax[cuda12]"
```

Restart the venv's Python so the new ``jaxlib`` is loaded. If
``jax.devices()`` still lists only CPUs, your NVIDIA driver is older
than the wheel requires — either update the driver or stay on CPU.

AMD and Intel GPUs have no JAX path today.

## Troubleshooting

See ``scripts/windows/README-windows.md`` for common issues (Python not
found, HF download stalls, OOM on ``mrt2_base``, path-length limits).
