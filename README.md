# colab-avatar — 零 API 费无头 Colab 1080P 数字人口播工厂

[English README](./README_EN.md)

**全程不开一个浏览器网页**，用本地终端（或 Claude Code / Antigravity / Cursor 等 AI Agent）直接调度 Google Colab 云端显卡（兼容免费版 `Tesla T4` 与 Pro/Ultra 闲置算力单元）：输入一段纯文字稿 + 10 秒个人原声种子，一键自动输出 **`1080P`、本人真实音色、`512×512` 逐帧唇齿对齐、`1.0x/1.11x` 双机位跳切、带描边字幕** 的成品 `.mp4`，跑完当场强制断电零空跑。

![终端一行命令调度云端 T4 出片并自动关机结算](docs/terminal-ledger.png)

---

## 核心特性

- **\$0 商业 API 费**：串联官方 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) + [`IndexTTS 2.5`](https://github.com/index-tts/index-tts)（零样本中文/英文声音克隆）+ [`LatentSync 1.6`](https://github.com/bytedance/LatentSync)（`512×512` 高清嘴型重绘）+ 可选 [`LivePortrait`](https://github.com/KwaiVGI/LivePortrait)（单张照片头部微动作与眨眼驱动）。
- **15GB 免费 `Tesla T4` 显存破壁补丁**：修复上游 `LatentSync` 因 `device_capability > 7` 误判 `T4 (7.5)` 回退 `fp32` 爆 `18GB` 显存的缺陷，开启原生 `fp16` + `vae.enable_slicing()` + `DeepCache`，**峰值显存仅 `7.5GB`**，单条双句 `1080P` 视频仅耗约 **`0.54` 个算力单元**（免费 Google 账号也可跑）。
- **跨风格全兼容（真人 / 欧美主播 / 皮克斯 3D 卡通）**：内置 `InsightFace` 阈值自适应调优，不仅支持真人实拍底片，也支持单张 AI 生成肖像或 3D 卡通分身。
- **从 8 秒玩具到完整长口播**：
  - 自动转标准 `25fps` 解决音画慢半拍；
  - 丢弃模型自带 `16kHz` 闷罐音轨，无损回填 `48kHz` 克隆原声；
  - 短句直裁、长句自动 **正放+倒放（Ping-Pong 数学级 0 跳帧）** 延展；
  - 单双句 **`1.0x / 1.11x` 双机位自动跳切** + `[BROLL: 图片路径]` 图文混排模式（切配图时不消耗嘴型渲染时间，立省 70% 算力）。
- **死锁级防空跑断电保险**：同时挂载 `SIGINT/SIGTERM` 信号捕获与 `try...finally: colab stop`，异常崩溃或 `Ctrl+C` 均自动销毁云端实例并核验 `Usage rate: 0.00/hr`。

![本地零显卡 × 云端无头 Colab 四步协同架构](docs/architecture.png)

---

## 效果与成本实测

内置全合成示例角色（`examples/elena_portrait_1080p.png` + `examples/elena_voice_seed_24k.wav`）在 `Tesla T4` 上的 `1080P` 抽帧效果：

![合成示例角色 T4 直出抽帧质检](docs/showcase-elena-qa.jpg)

![四种数字人口播路线单分钟成本与 T4 显存实测账本](docs/unit-economics.png)

---

## 3 分钟快速上手

### 1. 安装本地依赖与首次 Colab 授权（仅需 1 次）

本地只需有 `Python 3.10+`、`ffmpeg` 和 [`uv`](https://docs.astral.sh/uv/)（本机无需任何 NVIDIA 显卡）：

```bash
# 安装 Google 官方 Colab CLI 并完成首次 OAuth 登录（凭证存入系统钥匙串，后续永久免登）
uv tool install google-colab-cli
colab usage

# 克隆本仓库
git clone https://github.com/sannyii/colab-avatar.git
cd colab-avatar
```

### 2. 先用内置合成示例零配置试跑一条

仓库 `examples/` 目录已附带 100% AI 合成的测试人像与合成语音种子，可直接测试整条云端管线：

```bash
python3 make_video.py \
  --portrait examples/elena_portrait_1080p.png \
  --voice examples/elena_voice_seed_24k.wav \
  --text "大家好，镜头前其实没有真人演员。我只是一张图片加十秒声音，在云端显卡上跑出来的数字人。" \
  --out outputs/demo_elena_1080p.mp4
```

### 3. 放入你自己的两样永久原材料（建档 1 次，永久复用）

将以下两个文件放进 `assets/` 目录（已在 `.gitignore` 中默认忽略，绝不会被误提交到 Git）：

1. **`assets/voice.m4a`（或 `ref_voice_24k.wav`）**：用手机「语音备忘录」自然录 10～13 秒干声（无需手动转格式，脚本自动转 `24kHz` 单声道 PCM；录音校准词见 [`examples/prompts.md`](examples/prompts.md)）。
2. **`assets/base_active_1.mp4`**：拍一条 5～6 秒 **双手不进画面**、看着镜头自然呼吸眨眼微点头的竖屏 `1080P` 视频（或按 [`examples/prompts.md`](examples/prompts.md) 用 1 张照片生成）。

之后每次做新口播，只需输入纯文字：

```bash
# 方式 A：一行纯文字直出双机位跳切 + 字幕成片
python3 make_video.py \
  --text "以前拍一条口播视频，光是架相机打光就得折腾半天。现在连网页都不用开，写好文字就能全自动出片。"

# 方式 B：从文稿文件生成（支持穿插 [BROLL: 图片路径] 做 1~3 分钟深度长口播）
python3 make_video.py --file examples/demo_script.txt --out outputs/episode_01.mp4

# 方式 C：单张静态图 + 外部动作驱动视频（通过 LivePortrait 自动迁移头部微点头与眨眼，支持 3D 卡通角色）
python3 make_video.py \
  --portrait examples/pixar_avatar_1080p.png \
  --driving-video assets/base_active_1.mp4 \
  --voice assets/voice.m4a \
  --text "嗨，不用请动画师建骨骼，在终端敲一行命令，3D 卡通分身就能替你出镜口播。"
```

---

## 给本地 AI Agent 一键装上「无头 Colab 云端显卡技能」

本仓库同时打包了通用的安全调度脚本 [`scripts/colab_runner.py`](scripts/colab_runner.py) 与 AI Agent 技能规范 [`skills/google-colab/SKILL.md`](skills/google-colab/SKILL.md)，适用于 **Claude Code / Antigravity / Cursor / Codex**：

```bash
# 例：安装到 Claude Code 全局技能目录（Antigravity 可复制到 ~/.gemini/config/skills/google-colab/）
mkdir -p ~/.claude/skills/google-colab/scripts
cp skills/google-colab/SKILL.md ~/.claude/skills/google-colab/SKILL.md
cp scripts/colab_runner.py ~/.claude/skills/google-colab/scripts/colab_runner.py

# 随时查验云端是否有未关机的实例与实时算力余额
python3 scripts/colab_runner.py --status
```

---

## 开源致谢与合规声明

- 底层连接器与模型基于 [googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)、[index-tts/index-tts](https://github.com/index-tts/index-tts)、[bytedance/LatentSync](https://github.com/bytedance/LatentSync) 与 [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait)。
- 请仅使用您本人授权的肖像与声音，或 100% 原创合成虚拟形象进行创作，严禁用于未经授权的他人肖像/声音伪造。
- License: [MIT](./LICENSE)
