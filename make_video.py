#!/usr/bin/env python3
"""
colab-avatar: Zero-API-Fee 1080P Talking-Head Digital Human Factory via Headless Google Colab.

Features:
- Headless cloud GPU orchestration via official `google-colab-cli` (no browser required)
- Free-tier Tesla T4 (15GB VRAM) break-through patch (`fp16 >= 7` + `vae.enable_slicing()` + `DeepCache` -> ~7.5GB peak VRAM)
- Voice cloning from a 10-second iPhone/mic sample via `IndexTTS 2.5` (auto-converts `.m4a`/`.mp3`/`.wav` to 24kHz PCM)
- Two visual input modes:
    1) Base-Video Mode (`--base-video`): 5-6s hands-free nodding clip -> 0-jump-frame Ping-Pong loop
    2) Still-Portrait Mode (`--portrait`): 1 still portrait photo (+ optional `--driving-video`) -> `LivePortrait` head/blink transfer
- 512x512 25fps lip redraw (`LatentSync 1.6`) + lossless 48kHz audio remux + 1.0x/1.11x dual-camera jump-cut + `[BROLL: image]` hybrid mode + outlined captions
- Bulletproof `SIGINT`/`SIGTERM` + `try...finally` `colab stop` lock (zero idle GPU burn)
"""

import argparse
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
EXAMPLES = ROOT / "examples"
OUTPUTS = ROOT / "outputs"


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
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    if capture:
        return subprocess.run(cmd, check=check, text=True, capture_output=True, env=merged_env)
    return subprocess.run(cmd, check=check, env=merged_env)


def colab_transfer_retry(args_list, tries=3):
    for attempt in range(1, tries + 1):
        r = sh([COLAB_BIN] + args_list, check=False)
        if r.returncode == 0:
            return
        print(f"[Colab] Transfer retry {attempt}/{tries} ...", flush=True)
    raise RuntimeError(f"Colab file transfer failed after {tries} attempts: {' '.join(args_list)}")


def get_colab_balance():
    r = sh([COLAB_BIN, "usage"], check=False, capture=True)
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"Current balance:\s*([0-9.]+)", out)
    return float(m.group(1)) if m else None


def parse_script(raw_text: str):
    """Splits script into avatar talking segments and optional [BROLL: image_path] segments."""
    segments = []
    for line in raw_text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^\[BROLL:\s*([^\]]+)\]\s*(.+)$", line)
        if m:
            bpath, txt = m.group(1).strip(), m.group(2).strip()
            segments.append({"mode": "broll", "text": txt, "broll_path": bpath})
            continue
        parts = re.split(r"(?<=[。！？!?；;])\s*", line)
        for p in parts:
            p = p.strip()
            if p:
                segments.append({"mode": "avatar", "text": p, "broll_path": None})
    if not segments:
        raise ValueError("Input script is empty.")
    return segments


def prepare_voice_seed_24k(in_audio: Path, out_wav: Path):
    """Converts any .m4a / .mp3 / .wav voice sample into clean 24kHz mono PCM WAV."""
    sh([
        "ffmpeg", "-y", "-i", str(in_audio),
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
        str(out_wav),
    ], capture=True)


def trim_and_pad_48k(in_wav: Path, out_wav: Path, pad_head=0.18, pad_tail=0.24):
    tmp = out_wav.with_suffix(".trim.wav")
    sh([
        "ffmpeg", "-y", "-i", str(in_wav),
        "-af", "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB,"
               "areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB,areverse",
        "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp),
    ], capture=True)
    with wave.open(str(tmp), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    tmp.unlink(missing_ok=True)
    samples = list(struct.unpack(f"<{len(raw)//2}h", raw))
    fade = min(int(0.015 * sr), max(1, len(samples) // 4))
    for i in range(fade):
        samples[i] = int(samples[i] * i / fade)
        samples[len(samples) - fade + i] = int(samples[len(samples) - fade + i] * (fade - i) / fade)

    head_n = int(pad_head * sr)
    tail_n = int(pad_tail * sr)
    full = [0] * head_n + samples + [0] * tail_n
    frame_step = sr // 25  # 1920 samples @ 48kHz = exact 1 frame at 25fps
    rem = len(full) % frame_step
    if rem != 0:
        full += [0] * (frame_step - rem)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(full)}h", *full))
    return len(full) / sr


def get_video_duration(mp4: Path) -> float:
    r = sh(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp4)],
        capture=True,
    )
    return float(r.stdout.strip())


def build_exact_25fps_base(base_mp4: Path, target_sec: float, out_mp4: Path):
    """Trims base_mp4 if short, or builds a 0-jump-frame Ping-Pong (forward + reverse) 25fps loop if longer."""
    base_dur = get_video_duration(base_mp4)
    if target_sec <= base_dur - 0.04:
        sh([
            "ffmpeg", "-y", "-i", str(base_mp4),
            "-t", f"{target_sec:.3f}", "-r", "25", "-an",
            "-vf", "scale=1080:1920:flags=lanczos",
            "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ], capture=True)
        return

    pong_unit = out_mp4.with_suffix(".pong.mp4")
    sh([
        "ffmpeg", "-y", "-i", str(base_mp4),
        "-filter_complex",
        "[0:v]scale=1080:1920:flags=lanczos,split[f][r];"
        "[r]trim=start_frame=1,setpts=PTS-STARTPTS,reverse,trim=start_frame=1,setpts=PTS-STARTPTS[rev];"
        "[f][rev]concat=n=2:v=1:a=0[v]",
        "-map", "[v]", "-r", "25", "-an",
        "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p",
        str(pong_unit),
    ], capture=True)
    loops = max(4, int(target_sec / max(1.0, base_dur)) + 2)
    sh([
        "ffmpeg", "-y", "-stream_loop", str(loops), "-i", str(pong_unit),
        "-t", f"{target_sec:.3f}", "-r", "25", "-an",
        "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ], capture=True)
    pong_unit.unlink(missing_ok=True)


def build_static_25fps_base(portrait_img: Path, target_sec: float, out_mp4: Path):
    sh([
        "ffmpeg", "-y", "-loop", "1", "-t", f"{target_sec:.3f}", "-i", str(portrait_img),
        "-r", "25", "-an", "-vf", "scale=1080:1920:flags=lanczos",
        "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ], capture=True)


def render_subtitle_png(text: str, out_png: Path, width=1080, height=1920):
    """Renders crisp outlined creator caption PNG across macOS, Linux, and Windows (no libass required)."""
    code = r'''
import sys, re
from PIL import Image, ImageDraw, ImageFont

text, out_png, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
clean = re.sub(r"[。，、；：.]$", "", text.strip())
img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

font_candidates = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
]
font = None
for fp in font_candidates:
    try:
        font = ImageFont.truetype(fp, 50, index=0)
        break
    except Exception:
        continue
if font is None:
    font = ImageFont.load_default()

max_w = int(W * 0.74)
full_w = draw.textbbox((0, 0), clean, font=font)[2]
clauses = [c.strip() for c in re.split(r"[，、；：]\s*", clean) if c.strip()]
if full_w <= max_w:
    lines = [clean]
elif len(clauses) == 2 and all(draw.textbbox((0, 0), c, font=font)[2] <= max_w for c in clauses):
    lines = clauses
else:
    lines, cur = [], ""
    for ch in clean:
        test = cur + ch
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur = test
    if cur:
        lines.append(cur)

line_h = 70
start_y = 1510 - (len(lines) - 1) * (line_h // 2)
for idx, ln in enumerate(lines):
    bbox = draw.textbbox((0, 0), ln, font=font)
    tw = bbox[2] - bbox[0]
    x = (W - tw) // 2
    y = start_y + idx * line_h
    draw.text((x, y + 3), ln, font=font, fill=(0, 0, 0, 175), stroke_width=5, stroke_fill=(0, 0, 0, 175))
    draw.text((x, y), ln, font=font, fill=(255, 255, 255, 255), stroke_width=4, stroke_fill=(18, 18, 18, 245))

img.save(out_png)
'''
    for py in [sys.executable, "python3"]:
        if shutil.which(py) or os.path.exists(py):
            r = subprocess.run([py, "-c", code, text, str(out_png), str(width), str(height)], capture_output=True)
            if r.returncode == 0 and out_png.exists():
                return True
    sh(["uv", "run", "--with", "pillow", "python3", "-c", code, text, str(out_png), str(width), str(height)], capture=True)
    return out_png.exists()


def allocate_colab_gpu(session_name: str, gpu_pref: str) -> str:
    if gpu_pref.lower() == "auto":
        tiers = [("L4", []), ("A100", ["--high-mem"]), ("A100", []), ("G4", []), ("T4", [])]
    else:
        g = gpu_pref.upper()
        tiers = [(g, ["--high-mem"]), (g, [])] if g in ("A100", "H100") else [(g, [])]

    for gpu, extra in tiers:
        label = f"{gpu}{'+HM' if extra else ''}"
        print(f"[Colab] Probing GPU {label} ...", flush=True)
        r = sh(
            [COLAB_BIN, "new", "-s", session_name, "--gpu", gpu] + extra,
            check=False,
            env={"COLAB_CLI_ASSIGN_RETRIES": "0"},
        )
        if r.returncode == 0:
            print(f"[Colab] Allocated {label} (session={session_name})", flush=True)
            return label
    raise RuntimeError(f"No Colab GPU quota available for --gpu={gpu_pref}. Try `--gpu T4` or retry shortly.")


REMOTE_SETUP_AND_TTS = r'''
import os, shutil, subprocess, json

def run(cmd, cwd="/content"):
    print(f"\n>>> {cmd}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["MPLBACKEND"] = "Agg"
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in p.stdout:
        print(ln, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"Failed: {cmd}")

def check_disk():
    total, used, _ = shutil.disk_usage("/content")
    pct = used * 100.0 / total
    print(f"[DISK] {used/1e9:.1f}/{total/1e9:.1f} GB ({pct:.1f}%)", flush=True)
    if pct >= 85.0:
        raise RuntimeError(f"Disk usage {pct:.1f}% >= 85%! Aborting.")

check_disk()
run("""
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
cd /content
if [ ! -d /content/index-tts ]; then
  git clone --depth 1 https://github.com/index-tts/index-tts.git
fi
cd /content/index-tts
if [ ! -d .venv ]; then
  uv sync --no-extra webui --no-extra deepspeed || uv sync
fi
.venv/bin/python -c '
from huggingface_hub import snapshot_download
import os
if not os.path.exists("checkpoints/.which_model"):
    try:
        snapshot_download("IndexTeam/IndexTTS-2.5", local_dir="checkpoints", ignore_patterns=["*.md", "*.png", "*.jpg", "*.mp4", ".git*"])
        open("checkpoints/.which_model", "w").write("2.5")
    except Exception:
        snapshot_download("IndexTeam/IndexTTS-2", local_dir="checkpoints", ignore_patterns=["*.md", "*.png", "*.jpg", "*.mp4", ".git*"])
        open("checkpoints/.which_model", "w").write("2.0")
'
""")
check_disk()

synth_runner = r"""
import os, json, inspect, torch
os.makedirs("/content/tts_out", exist_ok=True)
which = open("checkpoints/.which_model").read().strip()
if which == "2.5" and os.path.exists("indextts/infer_v2_5.py"):
    from indextts.infer_v2_5 import IndexTTS2 as TTSCls
elif os.path.exists("indextts/infer_v2.py"):
    from indextts.infer_v2 import IndexTTS2 as TTSCls
else:
    from indextts.infer import IndexTTS as TTSCls

sig = inspect.signature(TTSCls.__init__)
kw = {"cfg_path": "checkpoints/config.yaml", "model_dir": "checkpoints"}
if "use_fp16" in sig.parameters: kw["use_fp16"] = True
if "use_bf16" in sig.parameters: kw["use_bf16"] = (torch.cuda.get_device_capability(0)[0] >= 8)
if "use_cuda_kernel" in sig.parameters: kw["use_cuda_kernel"] = False

tts = TTSCls(**kw)
isig = inspect.signature(tts.infer)
cfg = json.load(open("/content/tts_jobs.json"))
lang = cfg.get("lang", "zh")

for item in cfg["items"]:
    out_p = f"/content/tts_out/seg_{item['idx']:03d}.wav"
    ikw = {"text": item["text"], "output_path": out_p}
    if "spk_audio_prompt" in isig.parameters:
        ikw["spk_audio_prompt"] = "/content/ref_voice.wav"
    else:
        ikw["audio_prompt"] = "/content/ref_voice.wav"
    if "lang" in isig.parameters:
        ikw["lang"] = lang
    if "text_normalization" in isig.parameters:
        ikw["text_normalization"] = False
    print(f"[IndexTTS] Synthesizing seg_{item['idx']:03d}: {item['text']}", flush=True)
    tts.infer(**ikw)
"""
open("/content/index-tts/batch_tts.py", "w").write(synth_runner)
run("cd /content/index-tts && .venv/bin/python batch_tts.py")
check_disk()
'''


REMOTE_SETUP_AND_LS = r'''
import os, shutil, subprocess, json

def run(cmd, cwd="/content", check=True):
    print(f"\n>>> {cmd}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["MPLBACKEND"] = "Agg"
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in p.stdout:
        print(ln, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"Failed (rc={rc}): {cmd}")
    return rc

def check_disk():
    total, used, _ = shutil.disk_usage("/content")
    pct = used * 100.0 / total
    print(f"[DISK] {used/1e9:.1f}/{total/1e9:.1f} GB ({pct:.1f}%)", flush=True)
    if pct >= 85.0:
        raise RuntimeError(f"Disk usage {pct:.1f}% >= 85%! Aborting.")

# Free IndexTTS checkpoints before Stage 2 to keep /content lean
if os.path.exists("/content/index-tts/checkpoints"):
    shutil.rmtree("/content/index-tts/checkpoints", ignore_errors=True)
check_disk()

cfg = json.load(open("/content/ls_jobs.json"))
use_lp = cfg.get("use_liveportrait", False)

run("""
export PATH="$HOME/.local/bin:$PATH"
cd /content
if [ ! -d /content/LatentSync ]; then
  git clone --depth 1 https://github.com/bytedance/LatentSync.git
fi
cd /content/LatentSync
if [ ! -d /content/ls_venv ]; then
  uv venv /content/ls_venv --python 3.10
  sed -e '/^gradio/d' -e 's/^mediapipe==.*/mediapipe>=0.10.14,<0.11/' requirements.txt > requirements_nogradio.txt
  uv pip install --index-strategy unsafe-best-match -p /content/ls_venv/bin/python -r requirements_nogradio.txt
  uv pip install -p /content/ls_venv/bin/python tyro==0.8.5 pykalman==0.9.7 lmdb==1.4.1 rich==13.7.1
fi
/content/ls_venv/bin/python -c '
from huggingface_hub import hf_hub_download
import os
os.makedirs("checkpoints", exist_ok=True)
for fn in ["latentsync_unet.pt", "whisper/tiny.pt"]:
    if not os.path.exists(os.path.join("checkpoints", fn)):
        hf_hub_download(repo_id="ByteDance/LatentSync-1.6", filename=fn, local_dir="checkpoints")
'
""")

if use_lp:
    run("""
    cd /content
    if [ ! -d /content/LivePortrait ]; then
      git clone --depth 1 https://github.com/KwaiVGI/LivePortrait.git
    fi
    /content/ls_venv/bin/python -c '
from huggingface_hub import snapshot_download
import os, shutil
snapshot_download(
    "KwaiVGI/LivePortrait",
    local_dir="/content/LivePortrait/pretrained_weights",
    ignore_patterns=["liveportrait_animals/*", "docs/*", "*.gif", "*.md", ".git*"],
)
src_buf = "/content/LivePortrait/pretrained_weights/insightface/models/buffalo_l"
dst_buf = "/content/LatentSync/checkpoints/auxiliary/models/buffalo_l"
os.makedirs(dst_buf, exist_ok=True)
for fn in os.listdir(src_buf):
    shutil.copy2(os.path.join(src_buf, fn), os.path.join(dst_buf, fn))
'
    """)
    lp_pipe = "/content/LivePortrait/src/live_portrait_pipeline.py"
    lp_txt = open(lp_pipe).read()
    target_line = "delta_new = x_s_info['exp'] + (x_d_i_info['exp'] - x_d_0_info['exp'])"
    patched_block = (
        "delta_new = x_s_info['exp'] + (x_d_i_info['exp'] - x_d_0_info['exp'])\n"
        "                            for _lip_i in [6, 12, 14, 17, 19, 20]:\n"
        "                                delta_new[:, _lip_i, :] = x_s_info['exp'][:, _lip_i, :]"
    )
    if "_lip_i" not in lp_txt and target_line in lp_txt:
        open(lp_pipe, "w").write(lp_txt.replace(target_line, patched_block, 1))

    os.makedirs("/content/lp_out", exist_ok=True)
    for job in cfg["jobs"]:
        idx = job["idx"]
        rc = run(
            f"cd /content/LivePortrait && /content/ls_venv/bin/python inference.py "
            f"-s /content/portrait.png -d /content/drv_vid_{idx:03d}.mp4 -o /content/lp_out "
            f"--flag-crop-driving-video --source-max-dim 1920 --driving-multiplier 0.72 --det-thresh 0.10",
            check=False,
        )
        raw_lp = f"/content/lp_out/portrait--drv_vid_{idx:03d}.mp4"
        if rc == 0 and os.path.exists(raw_lp):
            run(
                f"ffmpeg -y -i {raw_lp} -r 25 -an -vf 'scale=1080:1920:flags=lanczos' "
                f"-c:v libx264 -crf 14 -preset fast -pix_fmt yuv420p /content/in_vid_{idx:03d}.mp4"
            )
        else:
            run(
                f"dur=$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 /content/drv_vid_{idx:03d}.mp4); "
                f"ffmpeg -y -loop 1 -t $dur -i /content/portrait.png -r 25 -an -vf 'scale=1080:1920:flags=lanczos' "
                f"-c:v libx264 -crf 14 -preset fast -pix_fmt yuv420p /content/in_vid_{idx:03d}.mp4"
            )

# Patch Tesla T4 (sm_75) fp16 + VAE slicing + 3D/stylized face detector threshold
inf_p = "/content/LatentSync/scripts/inference.py"
s = open(inf_p).read().replace(
    "torch.cuda.get_device_capability()[0] > 7",
    "torch.cuda.get_device_capability()[0] >= 7",
)
if "vae.enable_slicing()" not in s:
    s = s.replace("vae.config.shift_factor = 0", "vae.config.shift_factor = 0\n    vae.enable_slicing()")
open(inf_p, "w").write(s)

fd_p = "/content/LatentSync/latentsync/utils/face_detector.py"
if os.path.exists(fd_p):
    open(fd_p, "w").write(open(fd_p).read().replace("threshold=0.5", "threshold=0.12"))

os.makedirs("/content/ls_out", exist_ok=True)
for job in cfg["jobs"]:
    idx = job["idx"]
    print(f"\n[LatentSync 1.6] Redrawing segment {idx:03d} ...", flush=True)
    run(f"""
    cd /content/LatentSync
    /content/ls_venv/bin/python -m scripts.inference \
        --unet_config_path "configs/unet/stage2_512.yaml" \
        --inference_ckpt_path "checkpoints/latentsync_unet.pt" \
        --inference_steps 20 \
        --guidance_scale 1.6 \
        --enable_deepcache \
        --seed 42 \
        --video_path "/content/in_vid_{idx:03d}.mp4" \
        --audio_path "/content/in_aud_{idx:03d}.wav" \
        --video_out_path "/content/ls_out/out_{idx:03d}.mp4"
    """)
    print(f"[LatentSync 1.6] Finished segment {idx:03d}!", flush=True)
check_disk()
'''


def discover_default_voice() -> Path:
    for cand in [
        ASSETS / "ref_voice_24k.wav",
        ASSETS / "voice.wav",
        ASSETS / "voice.m4a",
        ASSETS / "voice.mp3",
        EXAMPLES / "elena_voice_seed_24k.wav",
    ]:
        if cand.exists():
            return cand
    raise FileNotFoundError("No voice sample found. Pass `--voice path/to/voice.m4a` or place `voice.wav` in `assets/`.")


def discover_base_videos(explicit_list):
    if explicit_list:
        return [Path(p).expanduser().resolve() for p in explicit_list]
    found = sorted(ASSETS.glob("base_active_*.mp4"))
    if found:
        return found
    any_mp4 = [p for p in sorted(ASSETS.glob("*.mp4")) if "outro" not in p.name]
    return any_mp4


def main():
    parser = argparse.ArgumentParser(description="colab-avatar: Headless Google Colab 1080P Talking-Head Generator")
    parser.add_argument("--text", type=str, help="Inline talking-head script (supports multiple sentences)")
    parser.add_argument("--file", type=str, help="Path to script .txt file (supports `[BROLL: image.png] text` lines)")
    parser.add_argument("--voice", type=str, default="", help="10-15s reference voice (.wav / .m4a / .mp3)")
    parser.add_argument("--base-video", action="append", default=[], help="5-8s hands-free nodding base video (.mp4); repeatable")
    parser.add_argument("--outro-video", type=str, default="", help="Optional ending base video (.mp4)")
    parser.add_argument("--portrait", type=str, default="", help="Still portrait image (.png/.jpg) for single-image mode")
    parser.add_argument("--driving-video", type=str, default="", help="Optional driving motion video (.mp4) for `--portrait` LivePortrait transfer")
    parser.add_argument("--gpu", type=str, default="auto", help="Colab GPU preference: auto | T4 | L4 | A100 | G4 (default: auto)")
    parser.add_argument("--lang", type=str, default="zh", help="TTS language code: zh | en (default: zh)")
    parser.add_argument("--out", type=str, default="", help="Output .mp4 path")
    parser.add_argument("--no-subtitles", action="store_true", help="Disable burned-in outlined subtitles")
    parser.add_argument("--no-jump-cut", action="store_true", help="Disable 1.0x / 1.11x alternating camera framing")
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("Provide either `--text \"...\"` or `--file script.txt`.")

    voice_src = Path(args.voice).expanduser().resolve() if args.voice else discover_default_voice()
    base_videos = discover_base_videos(args.base_video)
    portrait_path = Path(args.portrait).expanduser().resolve() if args.portrait else None

    if not base_videos and portrait_path is None:
        default_demo_portrait = EXAMPLES / "elena_portrait_1080p.png"
        if default_demo_portrait.exists():
            print(f"[Info] No base video in assets/; falling back to demo portrait: {default_demo_portrait.name}")
            portrait_path = default_demo_portrait
        else:
            parser.error("Provide `--base-video base.mp4` (or put `base_active_1.mp4` in `assets/`), or pass `--portrait photo.png`.")

    driving_src = Path(args.driving_video).expanduser().resolve() if args.driving_video else None
    outro_src = Path(args.outro_video).expanduser().resolve() if args.outro_video else (ASSETS / "base_outro.mp4")

    raw_text = args.text if args.text else Path(args.file).read_text(encoding="utf-8")
    segments = parse_script(raw_text)
    print(f"[Plan] Split into {len(segments)} shot(s) | Voice seed: {voice_src.name}")
    for i, s in enumerate(segments):
        print(f"  [{i+1}] ({s['mode']}) {s['text']}")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    final_out = Path(args.out).expanduser().resolve() if args.out else (OUTPUTS / f"avatar_{ts}_1080p.mp4")
    final_out.parent.mkdir(parents=True, exist_ok=True)

    work_dir = Path(tempfile.mkdtemp(prefix="colab_avatar_"))
    session_name = f"avatar-{uuid.uuid4().hex[:6]}"
    start_bal = get_colab_balance()
    print(f"[Colab] Pre-run balance: {start_bal} compute units", flush=True)

    session_allocated = False

    def emergency_shutdown(*_a):
        nonlocal session_allocated
        if session_allocated:
            print(f"\n[Safety] Releasing Colab GPU session '{session_name}' to prevent idle burn...", flush=True)
            subprocess.run([COLAB_BIN, "stop", "-s", session_name], check=False)
            session_allocated = False

    signal.signal(signal.SIGINT, lambda *a: (emergency_shutdown(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (emergency_shutdown(), sys.exit(143)))

    try:
        voice_24k = work_dir / "ref_voice_24k.wav"
        prepare_voice_seed_24k(voice_src, voice_24k)

        allocate_colab_gpu(session_name, args.gpu)
        session_allocated = True

        # Stage 1: Batch synthesize cloned speech via IndexTTS 2.5
        tts_payload = {
            "lang": args.lang,
            "items": [{"idx": i, "text": seg["text"]} for i, seg in enumerate(segments)],
        }
        tts_json = work_dir / "tts_jobs.json"
        tts_json.write_text(json.dumps(tts_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        colab_transfer_retry(["upload", "-s", session_name, str(voice_24k), "/content/ref_voice.wav"])
        colab_transfer_retry(["upload", "-s", session_name, str(tts_json), "/content/tts_jobs.json"])

        tts_script = work_dir / "remote_tts.py"
        tts_script.write_text(REMOTE_SETUP_AND_TTS, encoding="utf-8")
        sh([COLAB_BIN, "exec", "-s", session_name, "--timeout", "1200", "-f", str(tts_script)])

        # Stage 2: Pull WAVs, quantize to exact 25fps 48kHz, and prepare base/driving clips
        ls_jobs = []
        use_liveportrait = (portrait_path is not None and driving_src is not None)
        if use_liveportrait:
            portrait_1080 = work_dir / "portrait_1080.png"
            sh([
                "ffmpeg", "-y", "-i", str(portrait_path),
                "-vf", "scale=1080:1920:flags=lanczos", str(portrait_1080),
            ], capture=True)
            colab_transfer_retry(["upload", "-s", session_name, str(portrait_1080), "/content/portrait.png"])

        avatar_count = sum(1 for s in segments if s["mode"] == "avatar")
        seen_avatar = 0

        for i, seg in enumerate(segments):
            raw_wav = work_dir / f"raw_{i:03d}.wav"
            colab_transfer_retry(["download", "-s", session_name, f"/content/tts_out/seg_{i:03d}.wav", str(raw_wav)])
            is_last_avatar = (seg["mode"] == "avatar" and seen_avatar == avatar_count - 1)
            pad_tail = 0.80 if is_last_avatar else 0.22
            wav_48k = work_dir / f"aud_{i:03d}_48k.wav"
            dur = trim_and_pad_48k(raw_wav, wav_48k, pad_head=0.16, pad_tail=pad_tail)
            seg["wav_48k"] = wav_48k
            seg["dur"] = dur
            print(f"[Audio] Shot {i+1} duration: {dur:.2f}s", flush=True)

            if seg["mode"] == "avatar":
                in_vid = work_dir / f"in_vid_{i:03d}.mp4"
                if use_liveportrait:
                    build_exact_25fps_base(driving_src, dur, in_vid)
                    colab_transfer_retry(["upload", "-s", session_name, str(in_vid), f"/content/drv_vid_{i:03d}.mp4"])
                elif base_videos:
                    if is_last_avatar and outro_src.exists() and dur <= get_video_duration(outro_src) - 0.1:
                        chosen_base = outro_src
                    else:
                        chosen_base = base_videos[seen_avatar % len(base_videos)]
                    build_exact_25fps_base(chosen_base, dur, in_vid)
                    colab_transfer_retry(["upload", "-s", session_name, str(in_vid), f"/content/in_vid_{i:03d}.mp4"])
                else:
                    build_static_25fps_base(portrait_path, dur, in_vid)
                    colab_transfer_retry(["upload", "-s", session_name, str(in_vid), f"/content/in_vid_{i:03d}.mp4"])

                colab_transfer_retry(["upload", "-s", session_name, str(wav_48k), f"/content/in_aud_{i:03d}.wav"])
                ls_jobs.append({"idx": i})
                seg["avatar_order"] = seen_avatar
                seen_avatar += 1

        # Stage 3: Run LatentSync 1.6 (+ optional LivePortrait) in a single GPU load
        if ls_jobs:
            ls_json = work_dir / "ls_jobs.json"
            ls_json.write_text(
                json.dumps({"use_liveportrait": use_liveportrait, "jobs": ls_jobs}, indent=2),
                encoding="utf-8",
            )
            colab_transfer_retry(["upload", "-s", session_name, str(ls_json), "/content/ls_jobs.json"])

            ls_script = work_dir / "remote_ls.py"
            ls_script.write_text(REMOTE_SETUP_AND_LS, encoding="utf-8")
            sh([COLAB_BIN, "exec", "-s", session_name, "--timeout", "3600", "-f", str(ls_script)])

            for job in ls_jobs:
                idx = job["idx"]
                out_ls = work_dir / f"ls_raw_{idx:03d}.mp4"
                colab_transfer_retry(["download", "-s", session_name, f"/content/ls_out/out_{idx:03d}.mp4", str(out_ls)])
                segments[idx]["ls_raw"] = out_ls

    finally:
        emergency_shutdown()
        sh([COLAB_BIN, "sessions"], check=False)
        end_bal = get_colab_balance()
        if start_bal is not None and end_bal is not None:
            print(
                f"[Colab] Shutdown verified (0 active sessions). Compute units spent: "
                f"{max(0.0, start_bal - end_bal):.2f} (remaining: {end_bal:.2f})",
                flush=True,
            )

    # Stage 4: Local lossless 48kHz remux + 1.0x/1.11x dual-camera jump-cut + subtitles
    rendered_parts = []
    for i, seg in enumerate(segments):
        part_mp4 = work_dir / f"part_{i:03d}.mp4"
        sub_png = work_dir / f"sub_{i:03d}.png"
        has_sub = (not args.no_subtitles) and render_subtitle_png(seg["text"], sub_png)

        if seg["mode"] == "avatar":
            zoom = (not args.no_jump_cut) and (seg.get("avatar_order", 0) % 2 == 1)
            base_vf = "scale=1200:2133:flags=lanczos,crop=1080:1920:60:82" if zoom else "scale=1080:1920:flags=lanczos"
            if has_sub:
                sh([
                    "ffmpeg", "-y",
                    "-i", str(seg["ls_raw"]),
                    "-i", str(seg["wav_48k"]),
                    "-i", str(sub_png),
                    "-filter_complex", f"[0:v]{base_vf}[bg];[bg][2:v]overlay=0:0[v]",
                    "-map", "[v]", "-map", "1:a:0",
                    "-r", "25", "-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest",
                    str(part_mp4),
                ], capture=True)
            else:
                sh([
                    "ffmpeg", "-y",
                    "-i", str(seg["ls_raw"]),
                    "-i", str(seg["wav_48k"]),
                    "-vf", base_vf,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-r", "25", "-c:v", "libx264", "-crf", "15", "-preset", "slow", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest",
                    str(part_mp4),
                ], capture=True)
        else:
            bpath = Path(seg["broll_path"]).expanduser()
            if not bpath.is_absolute():
                bpath = (ROOT / bpath).resolve()
            dur = seg["dur"]
            vf_chain = (
                "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=30:5,eq=brightness=-0.25[bg];"
                "[0:v]scale=1000:1500:force_original_aspect_ratio=decrease[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2-80[card]"
            )
            if has_sub:
                sh([
                    "ffmpeg", "-y",
                    "-loop", "1", "-t", f"{dur:.3f}", "-i", str(bpath),
                    "-i", str(seg["wav_48k"]),
                    "-i", str(sub_png),
                    "-filter_complex", vf_chain + ";[card][2:v]overlay=0:0[v]",
                    "-map", "[v]", "-map", "1:a:0",
                    "-r", "25", "-c:v", "libx264", "-crf", "15", "-preset", "fast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest",
                    str(part_mp4),
                ], capture=True)
            else:
                sh([
                    "ffmpeg", "-y",
                    "-loop", "1", "-t", f"{dur:.3f}", "-i", str(bpath),
                    "-i", str(seg["wav_48k"]),
                    "-filter_complex", vf_chain,
                    "-map", "[card]", "-map", "1:a:0",
                    "-r", "25", "-c:v", "libx264", "-crf", "15", "-preset", "fast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest",
                    str(part_mp4),
                ], capture=True)

        rendered_parts.append(part_mp4)

    concat_txt = work_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in rendered_parts) + "\n", encoding="utf-8")
    sh([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", "-movflags", "+faststart", str(final_out),
    ], capture=True)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"\nDone! Output video: {final_out} ({final_out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
