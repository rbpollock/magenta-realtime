# Magenta RealTime on Windows (Path A)

Offline text-prompted music generation using the JAX backend. Runs on CPU.
Real-time streaming and the C++ engine are Apple-Silicon-only and not
covered here — see the upstream README.

## What works
- `MagentaRTJax` from PyPI (`magenta-rt[jax]`).
- Text-prompted generation with `mrt2_base`, `mrt2_small`, `mrt3_base`.
- 48 kHz stereo WAV output, frame-by-frame timing printed.

## What does NOT work on Windows (yet)
- `MagentaRTMlx`, `MagentaRTStdMlxfn`, `MagentaRTA2AMlxfn` — Apple-only.
- Audio-to-audio with input conditioning (the JAX CLI accepts `--use-a2a`
  but its `generate()` only takes text conditioning; input-audio A2A is
  MLX-only).
- The C++ engine, the `.app` bundles, the AUv3 plugin, the Max/Pd/SC
  externals — all Objective-C++ on Apple frameworks.
- Real-time streaming — by architecture, Apple Silicon only.

## One-time setup (PowerShell)

```powershell
cd C:\path\to\this\folder
powershell -ExecutionPolicy Bypass -File .\setup-windows.ps1
```

What it does:
1. Confirms Python 3.12 via the `py` launcher.
2. Creates `.venv` next to the script.
3. Installs `magenta-rt[jax]` and upgrades pip.
4. Sets `MAGENTA_HOME` to `%USERPROFILE%\Magenta\magenta-rt-v3`
   (overrides the upstream default of `~/Documents/Magenta/...`).
5. Downloads shared resources (`mrt models init`) and the
   `mrt2_base.safetensors` checkpoint via `mrt checkpoints download`.
6. Prints the JAX device list so you can confirm CPU vs CUDA.

Re-running is safe — already-present files are skipped.

## Generate audio

```powershell
.\.venv\Scripts\python.exe .\generate-windows.py --prompt "ambient pads with sub bass" --duration 8 --output out.wav
```

Other useful flags: `--model mrt2_small` (230M, faster), `--temperature`,
`--top-k`, `--cfg-musiccoca`. Run with `--help` for the full list.

## Optional: NVIDIA GPU acceleration

`magenta-rt[jax]` pulls CPU JAX by default. To use your NVIDIA card on
Windows, install the matching JAX CUDA wheel inside the venv:

```powershell
.\.venv\Scripts\pip.exe install --upgrade "jax[cuda12]"
```

Restart the venv's Python so the new jaxlib is loaded. If `jax.devices()`
still shows only CPUs, your CUDA driver is older than what the wheel needs —
re-run with no CUDA extra and accept CPU speed, or update the driver.

AMD / Intel GPUs: no JAX path exists at the moment.

## Troubleshooting

**`Python 3.12 not found`** — install from python.org. Tick
"Add Python to PATH" and "Install py launcher".

**HF download is slow / stalls** — `mrt models init` and
`mrt checkpoints download` pull a few GB from HuggingFace. A flaky
connection shows up as a `huggingface_hub` error with a partial
`.tmp` file left behind — delete it and re-run the script (it'll skip
what's already done).

**`OutOfMemory` on `mrt2_base`** — switch to `mrt2_small`
(230M params vs 2.4B) with `--model mrt2_small`. CPU also benefits from a
smaller model.

**`Permission denied` or path too long** — `MAGENTA_HOME` defaults to
`%USERPROFILE%\Magenta` to avoid `Documents`. If you set it elsewhere, keep
the full path under ~100 chars on Windows.

## Files in this folder

- `setup-windows.ps1` — one-time Windows setup.
- `generate-windows.py` — runnable generation script (CLI args).
- `README-windows.md` — this file.
