# colab-avatar — Zero-API-Fee Headless Google Colab 1080P Talking-Head Factory

[中文文档](./README.md)

Turn plain text + a 10-second voice sample into a **`1080P` (`25fps`, `48kHz`) talking-head video** directly from your terminal (or via local AI coding agents like Claude Code, Antigravity, Cursor, and Codex) using **headless Google Colab GPUs** — **zero browser tabs, \$0 paid video APIs, free-tier `Tesla T4 (15GB)` compatible, and guaranteed zero-idle-burn auto-shutdown**.

![Headless Colab T4 Run & Auto-Shutdown Ledger](docs/terminal-ledger.png)

---

## Highlights

- **\$0 Video API Spend**: Chains official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) + [`IndexTTS 2.5`](https://github.com/index-tts/index-tts) (zero-shot voice cloning) + [`LatentSync 1.6`](https://github.com/bytedance/LatentSync) (`512×512` 25fps lip redraw) + optional [`LivePortrait`](https://github.com/KwaiVGI/LivePortrait) (head micro-nod & blink transfer onto static photos or Pixar-style 3D avatars).
- **15GB Free-Tier `Tesla T4` VRAM Fix (`~7.5GB` Peak)**: Patches upstream `LatentSync` (`torch.cuda.get_device_capability()[0] > 7` -> `>= 7`) so `T4 (sm_75)` runs native `fp16` + `vae.enable_slicing()` + `DeepCache` instead of crashing at `>18GB` in `fp32`. Costs only **`~0.54` Colab compute units** (~4 cents of idle Pro/Ultra quota, or `\$0` on free Colab T4) for a 13s 2-shot `1080P` clip.
- **Production Pacing Out of the Box**:
  - Strict `25fps` normalization (eliminates progressive lip-sync drift);
  - Replaces `LatentSync`'s `16kHz` audio stream with the uncompressed **`48kHz`** `IndexTTS 2.5` master;
  - Seamless **0-jump-frame Ping-Pong loop** for long sentences + **`1.0x / 1.11x` dual-camera jump-cut** framing + `[BROLL: image.png]` slide-cutaway mode + crisp outlined subtitles.
- **Zero-Idle-Burn Iron Lock**: Dual `SIGINT/SIGTERM` + `try...finally: colab stop` guard ensures remote VMs terminate the instant outputs download (verifying `Active assignments: 0` and `Usage rate: 0.00/hr`).

---

## Quickstart

```bash
# 1. Install official Google Colab CLI & authenticate once (stored in OS Keychain)
uv tool install google-colab-cli
colab usage

# 2. Clone repo
git clone https://github.com/sannyii/colab-avatar.git
cd colab-avatar

# 3. Test immediately with bundled 100% synthetic portrait & voice seed
python3 make_video.py \
  --portrait examples/elena_portrait_1080p.png \
  --voice examples/elena_voice_seed_24k.wav \
  --text "大家好，镜头前其实没有真人演员。我只是一张图片加十秒声音，在云端显卡上跑出来的数字人。" \
  --out outputs/demo_elena_1080p.mp4
```

### Use Your Own Avatar (`assets/`, gitignored by default)

Drop a 10–13s voice memo (`assets/voice.m4a`) and a 5–6s hands-free nodding clip (`assets/base_active_1.mp4`) into `assets/` (see [`examples/prompts.md`](examples/prompts.md)), then generate unlimited videos from text:

```bash
python3 make_video.py --text "Your multi-sentence script goes here."
python3 make_video.py --file examples/demo_script.txt --out outputs/episode_01.mp4
```

### Universal AI Agent Skill (`skills/google-colab/SKILL.md`)

Give Claude Code, Antigravity, or Cursor safe on-demand cloud GPU execution (`scripts/colab_runner.py --status` / `--stop-all` / `--script`): see [`skills/google-colab/SKILL.md`](skills/google-colab/SKILL.md).

## Ethics & License

Only use portraits and voice recordings you own or have explicit permission to use, or 100% synthetic characters. Released under the [MIT License](./LICENSE).
