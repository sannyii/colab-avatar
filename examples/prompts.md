# Base Asset Prompts & 12-Second Voice Calibration Script

Use these battle-tested templates during your **one-time 5-minute setup** to prepare your permanent `assets/` folder.

---

## 1. 12-Second Mandarin Voice Recording Script (iPhone Voice Memos)

Hold your phone ~15–20 cm slightly below the corner of your mouth in a quiet bedroom (near curtains or a sofa to minimize echo), and read naturally with a slight smile:

> 嗨，我是你的名字。平时遇到有意思的新技术，我都习惯自己动手跑一遍，看一看实际用起来到底顺不顺手，值不值得推荐给大家。

AirDrop or copy the `.m4a` / `.wav` file to `assets/voice.m4a` (or pass `--voice path/to/recording.m4a` — `make_video.py` automatically converts it to clean `24kHz` mono PCM).

---

## 2. Option A: Zero-Cost Smartphone Base Video (0 Credits, No Subscription)

Prop your phone vertically (`9:16`, `1080P`), keep **both hands completely out of frame**, look naturally into the lens with gentle breathing, natural blinking, and slight micro-nods (lips closed or counting softly), and record **6 seconds**. Save as `assets/base_active_1.mp4`.

> **Why hands-free?** For sentences longer than 6 seconds, `make_video.py` extends your base clip using a **forward + reverse Ping-Pong loop**. Because the last forward frame and first reverse frame are identical, head micro-nods and eye blinks loop with **mathematical 0-frame seam** — whereas a raised hand reversing mid-air would give away the loop.

---

## 3. Option B: 1-Photo Generation Prompts (Google Flow / Nano Banana / Veo / Omni)

### Photorealistic Portrait Prompt (`9:16`, closed mouth, visible skin pores)
```text
Vertical 9:16 medium close-up portrait of the person from the reference photo sitting in a warm modern home study with soft bokeh bookshelf lighting, looking directly at the camera lens, gentle confident expression with mouth naturally closed, both hands resting below the frame out of sight, 85mm f/1.8 lens, natural skin texture with visible pores, realistic hair strands, cinematic soft key light, 4k photorealistic.
```

### Pixar 3D Stylized Avatar Prompt (`9:16`, 106-landmark compatible)
```text
Vertical 9:16 3D animated character portrait in modern Pixar feature film style, young tech creator wearing round eyeglasses and a cozy hoodie with silver headphones resting around neck, warm wooden indie studio background with soft fairy lights bokeh, looking straight into camera, friendly subtle closed-mouth smile, hands completely outside frame, expressive 3D facial geometry with clear nose bridge and lips, soft global illumination.
```

### First-Frame-to-Video Motion Prompt (5–8s Hands-Free Base Clip)
```text
Subtle natural talking-head base clip: the speaker looks directly into the camera lens, blinks naturally twice, breathes gently with slight realistic head micro-nods, shoulders relaxed, both hands stay completely out of frame below the bottom edge, camera locked steady on a tripod, consistent lighting and sharp facial focus.
```
