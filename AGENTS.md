# AGENTS.md — Magenta RealTime on Windows (Path A)

## What this branch is for

`windows/path-a` adds the smallest viable path for running Magenta
RealTime outside Apple Silicon: the JAX backend via `magenta-rt[jax]`.

It does NOT port the C++ engine, the macOS apps, the AUv3 plugin, or
the Max/Pd/SuperCollider externals. Those are Apple-only by design
(MLX on Metal + AppKit/AudioToolbox/CoreMIDI/WebKit).

## Scope decisions already made (do not relitigate)

- **Path A only.** Not Path B (rewrite the C++ engine on PyTorch/CUDA
  — multi-month). Not Path C (write a Windows-native app like Jam —
  separate product).
- **Zero upstream file modifications.** All work is in new files under
  `scripts/windows/`, `examples/python/*_jax.py`, and `docs/windows.md`.
  This keeps the diff trivially mergeable with future upstream pulls.
- **JAX A2A is text-only.** The upstream `MagentaRTA2AMlxfn` is the
  only path that takes input-audio conditioning. The JAX backend's
  `generate()` only accepts text conditioning. So
  `examples/python/a2a_file_to_file_jax.py` ignores the input file and
  explains why in-place. Do not try to "fix" this with a JAX-only
  implementation — there is no upstream JAX A2A code to call into.
- **Live A2A is MLX-only.** `examples/python/a2a_live_jax.py` exits
  with a clear message. Real-time streaming is architecturally
  Apple-Silicon-only.

## Files in this branch

| File | Purpose |
|---|---|
| `scripts/windows/setup-windows.ps1` | Idempotent Windows setup: Python 3.12 check, .venv, `magenta-rt[jax]`, set `MAGENTA_HOME`, fetch shared resources + checkpoint |
| `scripts/windows/generate-windows.py` | Text-prompted offline generation using `MagentaRTJax` |
| `scripts/windows/README-windows.md` | Plain-language Windows docs, troubleshooting |
| `examples/python/a2a_file_to_file_jax.py` | JAX port of the upstream A2A file-to-file example (input audio dropped) |
| `examples/python/a2a_live_jax.py` | Short refusal stub explaining live A2A is MLX-only |
| `docs/windows.md` | Doc page indexing the above |
| `AGENTS.md` | This file |

## What was verified before handoff

- All three `.py` files compile (`py_compile`).
- `MagentaRTJax`, `MUSICCOCA`, `audio.Waveform` resolve against an
  installed `magenta-rt[jax]` in a fresh venv.
- `a2a_file_to_file_jax.py` imports + smoke-runs top-level.
- No upstream files modified — `git diff main` shows only the 6 new
  files above.

## What was NOT verified

- PowerShell script — no `pwsh` on the Linux build host. The agent
  who runs `setup-windows.ps1` on a real Windows box is the first to
  see whether the script parses and runs end-to-end.
- End-to-end audio output. The host doing the first real run should
  confirm a WAV is written and `jax.devices()` matches the expected
  backend (CPU, or CUDA if installed).
- The HF / GCS download paths under `mrt models init` and
  `mrt checkpoints download`. These are upstream commands and were not
  exercised here.

## Handoff artifacts

- **GitHub**: pushed to
  `https://github.com/rbpollock/magenta-realtime` on branch
  `windows/path-a`.
- **Local clone** at `/home/service/workspace/magenta-realtime`
  on `windows/path-a` (tracking `origin/windows/path-a`).
- **Portable patch** at
  `/home/service/workspace/magenta-rt-windows-path-a.patch` —
  regenerate with
  `git format-patch main..HEAD --stdout -1 > /tmp/...patch`.
- **Windows entry point**: on a Windows box, after cloning the fork
  and checking out this branch, run
  `powershell -ExecutionPolicy Bypass -File .\scripts\windows\setup-windows.ps1`
  then
  `.\.venv\Scripts\python.exe .\scripts\windows\generate-windows.py --prompt "ambient pads" --duration 8 --output out.wav`.

## Quick commands the next agent might want

```bash
# Regenerate the patch after further edits
cd /home/service/workspace/magenta-realtime
git format-patch main..HEAD --stdout -1 \
    > /home/service/workspace/magenta-rt-windows-path-a.patch

# Re-verify Python files against an installed magenta-rt[jax]
python -m venv /tmp/mrt-venv
/tmp/mrt-venv/bin/pip install "magenta-rt[jax]"
for f in scripts/windows/generate-windows.py \
         examples/python/a2a_file_to_file_jax.py \
         examples/python/a2a_live_jax.py; do
  /tmp/mrt-venv/bin/python -m py_compile "$f"
done

# Confirm zero upstream drift
git diff --stat main
# Expected: only the 6 new files in this branch's first commit
```

## When you (next agent) should change course

- If the user asks for **real-time audio on Windows**: this branch
  will not get there. Path B is a months-long C++ engine rewrite on
  PyTorch/CUDA (or ONNX Runtime). Make a new branch, do not graft
  onto this one.
- If the user asks for a **Windows-native app**: Path C. New branch,
  new language (WinUI 3 / C++/Win32), wire to the Python backend or a
  ported C++ engine from Path B.
- If the user asks to **modify the upstream MLX examples** to also
  work on Windows: keep the changes minimal (lazy-import the backend)
  and verify the diff still works on macOS too. Better: extend the
  existing `*_jax.py` siblings rather than forking the originals.

## Things that look tempting but aren't worth doing here

- Adding a Windows CI matrix to `.github/workflows/`. Wait until the
  setup script has been run successfully on at least one real Windows
  box; otherwise the matrix will pin in place scripts that haven't
  earned their current shape yet.
- Wrapping the JAX backend in a fake "MLX-compatible" shim. The two
  APIs differ in non-trivial ways (e.g. JAX `generate()` doesn't take
  an input track); a shim would be more code than the new
  `_jax.py` siblings and would obscure what the script actually does.
- Reorganising `scripts/` to add a top-level `windows/` symlink. The
  `scripts/windows/` path is enough.
