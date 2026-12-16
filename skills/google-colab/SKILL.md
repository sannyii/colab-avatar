---
name: google-colab
description: >-
  Provision, run, sync files with, and safely tear down cloud GPUs/TPUs (A100, L4, G4, T4, CPU) on
  Google Colab from the local terminal via `google-colab-cli` (`colab`), with strict zero-idle-burn
  auto-shutdown and compute-unit accounting. Activate whenever the user asks to run heavy ML, TTS,
  video/lip-sync, Whisper transcription, or PyTorch workloads on headless Google Colab GPUs.
---

# Headless Google Colab GPU Operator (`google-colab`)

Run GPU/TPU workloads on Google Colab directly from a local terminal or AI coding agent (Claude Code, Antigravity, Cursor, Codex) without opening a browser tab — with guaranteed auto-shutdown and compute-unit accounting.

## 1. One-Time Prerequisites

```bash
uv tool install google-colab-cli
colab usage   # First run prints an OAuth2 link; authorize once to persist token in OS keychain
```

## 2. Recommended Safe Runner (`colab_runner.py`)

Prefer `scripts/colab_runner.py` over raw `colab new` calls — it enforces fast GPU waterfall probing, live unbuffered stdout streaming, sanitized subprocess env vars, and **`SIGINT`/`SIGTERM` + `try...finally` guaranteed `colab stop`**:

```bash
# 1) Check active sessions, 0.00/hr usage rate, and remaining compute units
python3 scripts/colab_runner.py --status

# 2) Emergency stop all active sessions and verify zero burn
python3 scripts/colab_runner.py --stop-all

# 3) Run a remote Python job on auto-selected GPU (L4 -> A100+HM -> A100 -> G4 -> T4)
python3 scripts/colab_runner.py \
  --gpu auto \
  --upload ./input.wav:/content/input.wav \
  --script ./remote_job.py \
  --download /content/out.mp4:./out.mp4 \
  --timeout 1800
```

## 3. Five Battle-Tested Safety Rules

1. **Zero Idle Burn Iron Rule**:
   - Idle Colab VMs continuously burn compute units even when no code is running.
   - **ALWAYS** wrap any `colab new -s <name>` session in `SIGINT`/`SIGTERM` signal handlers + `try ... finally: colab stop -s <name>` (or `colab stop --all`).
   - Before ending any task, run `colab sessions && colab usage` to confirm `No active sessions found on server` and `Usage rate: 0.00/hr`, and report starting vs. ending compute units.
2. **Fast GPU Waterfall (`COLAB_CLI_ASSIGN_RETRIES=0`)**:
   - Vanilla `colab new` retries HTTP 503 capacity shortages for ~3.5 minutes per tier. Prefix probes with `COLAB_CLI_ASSIGN_RETRIES=0` and waterfall `L4 -> A100 --high-mem -> A100 -> G4 -> T4`.
   - On **Tesla T4 (`sm_75`, 15 GB VRAM)**: upstream scripts checking `torch.cuda.get_device_capability()[0] > 7` fall back to `fp32` and OOM — always patch to `>= 7` (`torch.float16`, not `bf16`) and enable VAE/attention slicing.
3. **Avoid 30-Second Kernel Silence Timeouts (`--timeout`)**:
   - `colab exec` defaults to `--timeout 30` (disconnects if silent for 30s during large HuggingFace weight downloads). Always pass `--timeout 900` to `3600`.
4. **IPython Subprocess & Python 3.13 Isolation**:
   - Colab's default kernel runs Python `3.13+`. For ML repos pinned to Python `3.10` or `3.11`, create a clean isolated environment in 3 seconds: `uv venv /content/job_venv --python 3.10`.
   - Stream child stdout explicitly via `subprocess.Popen(..., stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)` -> `print(line, end="", flush=True)`.
   - Always inject `PYTHONUNBUFFERED=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, and **`MPLBACKEND=Agg`** (Colab's default `module://matplotlib_inline.backend_inline` crashes isolated virtualenvs on `import matplotlib`).
5. **236 GB Rootfs `<85%` Circuit Breaker**:
   - Check `shutil.disk_usage("/content")` (`<85%`), download only required checkpoint files (`hf_hub_download` / `ignore_patterns`), and pull finished artifacts immediately.
