# ComfyUI-H3-AnimeCadence

Nodes for making **MiniMax H3** video move like hand-drawn anime: drawings held on **2s / 3s**
instead of a new picture every frame. Includes a **character-only** mode that holds the character
while the background and camera keep moving smoothly, the way anime is actually shot.

### Full Pipeline Breakdown Video (`5m 04s` — Cadence v2, 4-Frame VAE Lip-Sync Fix, Satsuei Finish, Ref2VA & 15 s 1.0 MP Full Stack)

[![H3 Anime Pipeline Update Breakdown — click to watch full 5m 04s video with audio](assets/h3_anime_update_breakdown_preview.webp)](assets/h3_anime_update_breakdown.mp4)

*Click the preview above to watch the full narrated breakdown ([assets/h3_anime_update_breakdown.mp4](assets/h3_anime_update_breakdown.mp4)): `FastTail16 + Sol-Attn` (-39% speedup), `0.5 MP Relay` vs `1.0 MP RelayVSR`, `Anime Cadence v2` (`RAFT-Small` + 3D zoom guard + 2× sharper pan faces + 4-frame VAE lip-sync fix), `Anime Satsuei Finish` (`6×` layer diff), the 7-group FL2VA & Ref2VA full-stack workflows, and 15 s low-VRAM/RAM fixes.*

---

![raw H3 vs Anime Cadence](assets/demo_anime_cadence.gif)

*Plain H3 (no LoRA). Left: raw output, a new picture every frame (24 drawings/s). Right: the same
frames through **Anime Cadence**, each drawing held for 2 frames (12/s). The bars show when the
picture actually changes.* ([mp4](assets/demo_anime_cadence.mp4))

![raw H3 vs Anime Cadence, train platform](assets/demo_anime_cadence_train.gif)

*Plain H3 (no LoRA), "2d anime style". H3 animates her on 2s by itself in the close-up, then slips to
a new picture every frame when the train pulls in and the wind hits (24/s). Anime Cadence puts that
ending back on 2s (12/s); the rest stays as H3 drew it.* ([mp4](assets/demo_anime_cadence_train.mp4))

---

## The idea in one paragraph

In animation, 24 fps doesn't mean a new drawing every frame. Most anime holds each drawing for
2 or 3 frames ("on twos / threes"). H3 mostly knows this: write a style word like *"2d anime style"*
and it animates characters on 2s by itself. But it slips back into a new picture every frame (the
smooth, floaty, CG look) when the **camera moves** or during **fast physical motion** (trains, wind,
flying objects). These nodes find those stretches and re-time them onto 2s/3s, following the timing
H3 already chose, and keep the sharpest frame of each held drawing.

These nodes fix **timing**. Fast-motion **smearing/melting** is a different problem with its own pack:
[ComfyUI-H3-FastDerope](https://github.com/tazmannner/ComfyUI-H3-FastDerope) (a faster, motion-gated version of
the de-rope from [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes)). Its example 02 ends with
Anime Cadence, so the two chain naturally.

**SAM is optional.** The default path (workflows 01 and 02) re-times the whole frame and needs no masks.
Character-only holds take any mask; SAM2 or this pack's SAM v1 tracker are just two ways to get one.

### What's ours, and what isn't

- **Ours:** the nodes in this repo (re-timing with auto 2s/3s detection and sharpest-frame pick,
  character-only holds, the measure node, the optional SAM v1 tracker, the experimental hold guide), the example
  workflows, the demo/analysis tools, and the test results in "What we learned".
- **Not ours:** the framing of the problem, cadence as the thing video models get wrong and the way we measure it,
  comes from **Alvdansen Labs' "Animating on Twos"**. The de-rope (smear fix) is **MAINodes** (matlowai); our faster
  version of it is a separate pack.
  Masks come from **SAM / SAM2** (Meta, via Kijai's nodes), the tiny VAE from **madebyollin**, the video
  model from **MiniMax**. Holding drawings on 2s/3s is ordinary animation practice. See [Thank you](#thank-you).

---

## Nodes

**Core** (no extra installs):

| node | what it does | example workflow |
|---|---|---|
| **Anime Cadence: Hold on 2s/3s** | re-times any clip onto 2s/3s with shot-cut locking; `auto` follows the hold length + phase H3 already chose; `camera=follow` keeps 2D pans and 3D moves smooth on 1s with zero zoom pulsation or face blur | [01](example_workflows/01_anime_cadence_on_a_clip.json), [02](example_workflows/02_h3_t2v_plus_anime_cadence.json), [06](example_workflows/06_cadence_v2_and_satsuei_finish.json) |
| **Anime Satsuei Finish (Ink + Bloom + Grain)** | fast GPU 2D anime compositing finish (~2.4 s / 5 s at 1080p): deepens thin dark ink lines, adds subtle optical highlight T-filter bloom (`threshold=0.85` keeps sunlit skin crisp), and fine monochromatic BD grain | [06](example_workflows/06_cadence_v2_and_satsuei_finish.json) |
| **Anime Cadence: Measure** | prints how much of a clip is on 1s / 2s / 3s | [01](example_workflows/01_anime_cadence_on_a_clip.json) |
| **Anime Cadence: Character Only** | holds only the masked character on 2s/3s; background/camera stay on ones. Takes **any** per-frame mask | [03](example_workflows/03_optional_character_cadence_sam2.json), [04](example_workflows/04_optional_character_cadence_sam_v1.json) |

**Optional** (only registered when `segment-anything` is installed; menu *AnimeCadence/optional (SAM)*):

| node | what it does | example workflow |
|---|---|---|
| **Character Mask Track (SAM, optional)** | per-frame character mask from one click, using the original Segment Anything (SAM v1) | [04](example_workflows/04_optional_character_cadence_sam_v1.json) |

**Experimental** (menu *AnimeCadence/experimental*):

| node | what it does | example workflow |
|---|---|---|
| **H3 Hold Guide** | in-sampler nudge toward held drawings via the tiny taeh3 VAE | [05](example_workflows/05_experimental_hold_guide.json) |

Drag any `.json` from [`example_workflows/`](example_workflows/) onto the ComfyUI canvas (they also
show up in ComfyUI's template browser under this pack).

### Anime Cadence: Hold on 2s/3s

`images` in, same number of frames out, re-timed.

1. Measures how much the picture changes frame to frame.
2. Splits the clip into hold slots (one per drawing). `auto` tries "every 2" and "every 3" at every
   starting phase and picks the one that best matches the changes H3 already made, shot by shot: footage
   that is already on 2s (a style LoRA, a Drawing De-rope burst) keeps its own drawings even when each
   shot has a different phase, instead of a one-frame-off grid holding every drawing twice (4s).
3. In each slot, keeps one frame and repeats it. `pick = sharpest` uses the frame with the crispest
   lines (Laplacian variance), so smeared in-betweens are dropped.

| widget | meaning | used in |
|---|---|---|
| `mode` | `auto` (recommended), `auto_twos`, `auto_threes`, `twos`, `threes`, `fours`, `adaptive` (new drawing once the image has moved enough: fast → 2s, slow → 3s/4s) | always |
| `pick` | `sharpest`, `first` (keeps one-frame impact flashes), `middle` | always |
| `min_hold` / `max_hold` / `sensitivity` | bounds and eagerness of `adaptive` | adaptive only |
| `offset` | starting phase | fixed modes only |
| `camera` | what happens while the camera moves: `hold` (default, whole frame held, camera steps on 2s), `smooth` (camera moves stay on 1s, holds only where the camera is still), `follow` (**v2 recommended**: dense GPU RAFT-Small optical flow with automatic Farneback fallback + outer-border background RANSAC + 3D zoom/parallax guard + Lanczos4 pan-warp + strict hard-cut lock. Pure 2D pans glide on 1s with crisp drawings on 2s/3s and zero face blur; 3D zooms/dolly parallax automatically stay on 1s with zero background pulsation). `smooth`/`follow` need OpenCV | always |
| `drawing_starts` (input) | reuse the holds of an earlier run (wire its `drawing_starts` output), e.g. on a hires re-render of the same clip, instead of deciding them again | optional |

Outputs: `images`, `report` (e.g. *"124 frames → 62 drawings (12.0 drawings/s @24fps). holds: 2s x62. camera=follow (raft_small): moving 57/124 (pan-warped 10, 3D/fallback-1s 21)"*), `drawing_starts`.

### Anime Satsuei Finish (Ink + Bloom + Grain)

A lightweight pure-PyTorch GPU compositing node (~2.4 s for 5 s / ~7 s for 15 s at 1920×1088 on an RTX 5090, zero extra installs) designed to sit right after **Anime Cadence**:

| widget | default | what it does |
|---|---|---|
| `ink_darken` | `0.08` | subtly deepens thin dark top-hat ink lines without adding bright sharpening halos (`0` = off) |
| `bloom_strength` | `0.14` | multi-scale optical T-filter screen glow on bright highlights, sparks, and skies (`0` = off) |
| `bloom_threshold` | `0.85` | luma threshold for bloom; `0.85` keeps bright sunlit skin tones crisp while blooming clouds and sword sparks |
| `bloom_radius` | `14.0` | diffusion radius (half-res pixels) |
| `grain_strength` | `0.012` | subtle monochromatic Blu-ray luma grain (midtone-weighted) that masks flat-cel banding (`0` = off) |
| `seed` | `42` | deterministic grain RNG seed |

### Anime Cadence: Character Only (optional, any mask)

![raw vs whole-frame hold vs character-only hold](assets/demo_character_cadence.gif)

*Left: raw H3. Middle: whole-frame hold (camera move also steps on 2s). Right: character-only hold:
she's on 2s, the street, steam and camera move every frame.* ([mp4](assets/demo_character_cadence.mp4))

A mask gives the character's shape per frame. For each hold slot the node pastes the held drawing of
the character (union of the held and current mask, grown by `grow` px, soft edge `feather` px) over the
**current** frame. So the character changes every 2–3 frames while the background stays live.

Masks can come from anything that outputs a per-frame `MASK`. Two tested options: **SAM2**
([kijai/ComfyUI-segment-anything-2](https://github.com/kijai/ComfyUI-segment-anything-2), workflow 03; give 2–3
pixel points on the character in frame 0), or this pack's optional **Character Mask Track (SAM)** (workflow 04;
one click as a fraction of the frame, needs `segment-anything` and the SAM v1 checkpoint in `models/sams`).
SAM2 gives cleaner masks:

![SAM2 (top) vs SAM v1 tracker (bottom)](assets/sam2_vs_samv1_masks.png)

### Fast-motion smear? See ComfyUI-H3-FastDerope

Smearing and melting during fast action is not a timing problem, and it moved to its own pack:
[ComfyUI-H3-FastDerope](https://github.com/tazmannner/ComfyUI-H3-FastDerope). It is the MAINodes de-rope made
cheaper (temporal window attention for the slowed-down pass, taeh3 for the throwaway decode/encode) and gated to
redraw only sustained extreme motion, so dialogue and calm shots are left exactly as rendered. Its example 02
finishes with Anime Cadence from this pack.

### H3 Hold Guide (experimental)

Each sampling step the predicted video is decoded with the tiny **taeh3** VAE, held on the 2s/3s the model
is already choosing, re-encoded, and the prediction is nudged toward it. In our tests it never hurt and
cost ~10%, but the average effect was mild. Anime Cadence after decode does most of the work.
`width/height/length` must match the H3 Image-to-Video node.

---

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/tazmannner/ComfyUI-H3-AnimeCadence
```

Restart ComfyUI. Core nodes need nothing beyond ComfyUI. Optional, per workflow:

| for | install |
|---|---|
| all example workflows (video load/save) | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) |
| workflows 02, 05 (render with H3) | MiniMax H3 models in ComfyUI: `minimax_h3_fl2va_pruned_int8_convrot`, `qwen3vl_32b_minimax_h3_*`, `minimax_h3_video_vae_fp16` (see [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)) |
| workflow 03 (optional, SAM2 masks) | [kijai/ComfyUI-segment-anything-2](https://github.com/kijai/ComfyUI-segment-anything-2) (downloads `sam2.1_hiera_base_plus`, ~160 MB, on first run) |
| workflow 04 (optional, SAM v1 tracker) | `pip install segment-anything` (or `pip install ".[sam]"`) and a SAM v1 checkpoint (e.g. `sam_vit_b_01ec64.pth`) in `models/sams` |
| workflow 05 (experimental Hold Guide) | `taeh3.safetensors` from [madebyollin/taehv](https://github.com/madebyollin/taehv) in `models/vae_approx` (needs the version with an encoder) |

## What we learned testing H3

- **H3's VAE keeps twos.** The Animating on Twos paper lists this as an open risk; in our measurement real
  on-twos anime survived H3's encode→decode almost perfectly, so the every-frame motion comes from the
  generator, not the latent format.
- **"2d anime style" switches on anime timing.** Same prompt/seed without style words, H3 renders live
  action and changes every frame. With them, characters go on 2s. A LoRA trained on *still images* changes
  the look, not the timing.
- **Camera motion is what pushes H3 back to ones.** With a locked-off camera, H3 already animates the
  character on 2s and these nodes change almost nothing:

  ![static camera: H3 already on 2s](assets/demo_static_camera_already_on_2s.gif)

- **A LoRA trained on real anime clips (native 24 fps) learns the timing itself**: in our test it was
  ~98% on twos for the whole frame, and these nodes had nothing to fix. This agrees with the Animating on
  Twos paper's case that fine-tuning on real cadence is the real fix. The nodes matter most for plain H3
  and image-trained style LoRAs.
- **Never resample anime training clips to 25/30 fps.** Duplicated frames break the 2/3 pattern.
- **Smear/melting is a different problem from timing.** MAINodes' de-rope fixes it; our faster, motion-gated
  version and what we found about *why* H3 smears are in
  [ComfyUI-H3-FastDerope](https://github.com/tazmannner/ComfyUI-H3-FastDerope).

## Tools (no ComfyUI needed)

- `tools/cadence_analyze.py clip.mp4` measures a clip's cadence (1s/2s/3s histogram, per-tile, optional
  camera-pan compensation). The measurement method follows Appendix C of the Animating on Twos paper.
- `tools/showcase.py out.mp4 raw.mp4 retimed.mp4 [--realtime-only]` makes the side-by-side demo with the
  drawing-change ticker used in the GIFs above.

Both need `ffmpeg`, `numpy` and `Pillow`.

## Limitations

- Holding the whole frame on a moving camera also steps the camera; set `camera` to `follow` or `smooth`, or use Anime Cadence: Character Only for those shots.
- `pick = sharpest` can swap an intended one-frame impact flash for a neighbouring crisp drawing (use `first`).
- Character Only mode: one prompt per shot; a thin soft edge around the character shows one frame of older
  background during fast camera moves (raise `feather`).
- Tested on MiniMax H3 at 768×576 and 1024×576, 4–15 s clips, by eye on the fastest frames. Not a benchmark.

---

## Thank you

This work stands on other people's generosity. Big thanks to:

- **matlowai** for [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes)
  ([demo page](https://matlowai.github.io/ComfyUI-MAINodes/)). Its de-rope pipeline is the fix for fast-motion
  smearing in H3 that our separate FastDerope pack builds on.
- **Minta Carlson and Timothy Bielec of [Alvdansen Labs](https://github.com/alvdansen)** for
  ["Animating on Twos: Training Keyframe-Animation Adapters on a Pretrained Video Model"](https://github.com/alvdansen/animating-on-twos)
  and their [H3 keyframe-animation adapters](https://huggingface.co/alvdansen/h3-keyframe-animation).
  Their paper framed the whole problem: cadence is the axis video models drift on and metrics can't see.
- **MiniMax** for releasing [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) as open weights.
- **Kijai** for [ComfyUI-segment-anything-2](https://github.com/kijai/ComfyUI-segment-anything-2) and the
  converted SAM2 weights, and **Meta AI** for [Segment Anything](https://github.com/facebookresearch/segment-anything)
  and SAM2.
- **madebyollin** for [taehv / taeh3](https://github.com/madebyollin/taehv), the tiny H3 VAE.
- **Kosinkadink** for [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) and
  the [ComfyUI](https://github.com/comfyanonymous/ComfyUI) team.
- **[Claude](https://www.anthropic.com/claude) (Anthropic)**, via Claude Code, which wrote the nodes, tools
  and example workflows, ran the experiments and comparisons behind the findings above, and put together
  this repo, working from tazmannner's direction, testing and review.

## Credits and related work (details)

All code in this repository was written for this project; no code was copied from the projects below.

- **ComfyUI-MAINodes** by matlowai (GPL-3.0): the de-rope pipeline for fast-motion smearing. Not used by
  this pack any more; see ComfyUI-H3-FastDerope.
- **"Animating on Twos"** by Minta Carlson and Timothy Bielec, Alvdansen Labs (text CC BY 4.0). Ideas used
  (no code, adapters or workflows from that repo are used here):
  - the cadence measurement in `tools/cadence_analyze.py` (held-frame run length with a threshold relative to
    the clip's own step distribution) follows their Appendix C;
  - our dataset cadence-tagging approach follows their caption guidance (§5: cadence words like "on twos" only
    where literally true, no negations);
  - "on twos by holding every other drawing" (their Appendix E; also standard animation practice) is the idea
    our fixed twos mode applies after rendering;
  - their argument that video models drift to smooth "hedged" motion and that pixel metrics are blind to
    cadence shaped our evaluation (graded by eye on the fastest frames).
- **Segment Anything** (Meta, Apache-2.0) for SAM v1; **SAM2** via Kijai's ComfyUI-segment-anything-2.
- **taeh3** tiny VAE by madebyollin (taehv).
- Laplacian-variance sharpness and "on twos" holds are standard image-processing / animation practice.
- Demo clips are plain MiniMax H3 renders (no LoRA) made for this project.

## License

[MIT](LICENSE).
