#!/usr/bin/env python3
"""
Universal Safe Headless Google Colab GPU Job Runner (`colab_runner.py`).

Wraps `google-colab-cli` (`colab`) with:
- Fast zero-retry GPU waterfall allocation (`L4 -> A100+HM -> A100 -> G4 -> T4`)
- Live unbuffered stdout/stderr streaming from isolated Python virtualenvs
- Sanitized remote subprocess environment (`MPLBACKEND=Agg`, `PYTHONUNBUFFERED=1`)
- Automatic retry on transient upload/download timeouts
- Bulletproof `SIGINT`/`SIGTERM` + `try...finally` `colab stop` shutdown & compute-unit ledger check
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import uuid
from pathlib import Path


def resolve_colab_bin() -> str:
    env_bin = os.environ.get("COLAB_BIN")
    if env_bin and (shutil.which(env_bin) or os.path.exists(env_bin)):
        return env_bin
    found = shutil.which("colab")
    if found:
        return found
    local_bin = Path.home() / ".local/bin/colab"
    if local_bin.exists():
        return str(local_bin)
    return "colab"


COLAB_BIN = resolve_colab_bin()


def sh(cmd, check=True, capture=False, env=None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    if capture:
        return subprocess.run(cmd, check=check, text=True, capture_output=True, env=merged)
    return subprocess.run(cmd, check=check, env=merged)


def get_balance():
    r = sh([COLAB_BIN, "usage"], check=False, capture=True)
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"Current balance:\s*([0-9.]+)", out)
    return (float(m.group(1)) if m else None), out.strip()


def print_status():
    print("=== Colab Active Sessions ===", flush=True)
    sh([COLAB_BIN, "sessions"], check=False)
    print("\n=== Colab Compute Unit Usage ===", flush=True)
    _, txt = get_balance()
    print(txt, flush=True)


def stop_all():
    print("=== Stopping ALL Colab Sessions ===", flush=True)
    sh([COLAB_BIN, "stop", "--all"], check=False)
    print_status()


def allocate_gpu(session_name: str, gpu_pref: str) -> str:
    if gpu_pref.lower() == "cpu":
        sh([COLAB_BIN, "new", "-s", session_name], env={"COLAB_CLI_ASSIGN_RETRIES": "0"})
        return "CPU"

    if gpu_pref.lower() == "auto":
        candidates = [("L4", []), ("A100", ["--high-mem"]), ("A100", []), ("G4", []), ("T4", [])]
    else:
        g = gpu_pref.upper()
        candidates = [(g, ["--high-mem"]), (g, [])] if g in ("A100", "H100") else [(g, [])]

    for gpu, extra in candidates:
        label = f"{gpu}{'+HM' if extra else ''}"
        print(f"[colab_runner] Trying {label} (session={session_name}) ...", flush=True)
        r = sh(
            [COLAB_BIN, "new", "-s", session_name, "--gpu", gpu] + extra,
            check=False,
            env={"COLAB_CLI_ASSIGN_RETRIES": "0"},
        )
        if r.returncode == 0:
            print(f"[colab_runner] Allocated {label}!", flush=True)
            return label
    raise RuntimeError(f"Failed to allocate Colab runtime for --gpu={gpu_pref}")


def transfer_with_retry(args_list, tries=3):
    for attempt in range(1, tries + 1):
        r = sh(args_list, check=False)
        if r.returncode == 0:
            return
        print(f"[colab_runner] Transfer retry {attempt}/{tries} ...", flush=True)
    raise RuntimeError(f"Transfer failed after {tries} attempts: {' '.join(args_list)}")


def parse_pair(pair_str: str):
    if ":" not in pair_str:
        raise ValueError(f"Expected SRC:DST pair, got '{pair_str}'")
    return pair_str.split(":", 1)


def main():
    p = argparse.ArgumentParser(description="Safe Headless Google Colab GPU Job Runner")
    p.add_argument("--status", action="store_true", help="Show active sessions and compute-unit balance")
    p.add_argument("--stop-all", action="store_true", help="Stop all active sessions and verify 0.00/hr burn")
    p.add_argument("--script", type=str, help="Local Python script to execute on the Colab VM")
    p.add_argument("--cmd", type=str, help="One-liner shell command to run inside /content on the Colab VM")
    p.add_argument("--gpu", type=str, default="auto", help="auto | L4 | A100 | G4 | T4 | cpu (default: auto)")
    p.add_argument("--upload", action="append", default=[], help="LOCAL_PATH:REMOTE_PATH (repeatable)")
    p.add_argument("--download", action="append", default=[], help="REMOTE_PATH:LOCAL_PATH (repeatable)")
    p.add_argument("--timeout", type=int, default=1800, help="Kernel silence timeout in seconds (default: 1800)")
    args = p.parse_args()

    if args.status:
        print_status()
        return
    if args.stop_all:
        stop_all()
        return
    if not args.script and not args.cmd:
        p.error("Provide --status, --stop-all, --script <file.py>, or --cmd '<shell command>'")

    session_name = f"job-{uuid.uuid4().hex[:6]}"
    start_bal, _ = get_balance()
    print(f"[colab_runner] Starting balance: {start_bal} compute units", flush=True)

    allocated = False

    def cleanup(*_a):
        nonlocal allocated
        if allocated:
            print(f"\n[colab_runner] Releasing Colab VM '{session_name}' ...", flush=True)
            subprocess.run([COLAB_BIN, "stop", "-s", session_name], check=False)
            allocated = False

    signal.signal(signal.SIGINT, lambda *a: (cleanup(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (cleanup(), sys.exit(143)))

    try:
        allocate_gpu(session_name, args.gpu)
        allocated = True

        for pair in args.upload:
            lpath, rpath = parse_pair(pair)
            transfer_with_retry([COLAB_BIN, "upload", "-s", session_name, str(Path(lpath).expanduser().resolve()), rpath])

        if args.script:
            sh([
                COLAB_BIN, "exec", "-s", session_name,
                "--timeout", str(args.timeout),
                "-f", str(Path(args.script).expanduser().resolve()),
            ])

        if args.cmd:
            wrapper = (
                "import os, subprocess\n"
                "env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'MPLBACKEND': 'Agg'}\n"
                f"p = subprocess.Popen(['bash', '-lc', {args.cmd!r}], cwd='/content', env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                "for ln in p.stdout: print(ln, end='', flush=True)\n"
                "rc = p.wait()\n"
                "if rc != 0: raise SystemExit(rc)\n"
            )
            subprocess.run(
                [COLAB_BIN, "exec", "-s", session_name, "--timeout", str(args.timeout)],
                input=wrapper,
                text=True,
                check=True,
            )

        for pair in args.download:
            rpath, lpath = parse_pair(pair)
            dst = Path(lpath).expanduser().resolve()
            dst.parent.mkdir(parents=True, exist_ok=True)
            transfer_with_retry([COLAB_BIN, "download", "-s", session_name, rpath, str(dst)])

    finally:
        cleanup()
        sh([COLAB_BIN, "sessions"], check=False)
        end_bal, usage_txt = get_balance()
        print(usage_txt, flush=True)
        if start_bal is not None and end_bal is not None:
            print(f"[colab_runner] Compute units consumed: {max(0.0, start_bal - end_bal):.2f} ({start_bal:.2f} -> {end_bal:.2f})", flush=True)


if __name__ == "__main__":
    main()
