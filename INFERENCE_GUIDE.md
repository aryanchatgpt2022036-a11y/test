# FLOAT Inference Guide

## Checkpoint Types

Every checkpoint saved by `train.py` produces three files for a given step:

| File | Contents | Use for |
|---|---|---|
| `float_stepNNNNNNN.pth` | Nested dict: `{step, model_state_dict, optimizer_state_dict, scheduler_state_dict, opt, wandb_run_id}` | **Resuming training** (`--resume_path`) |
| `float_stepNNNNNNN_inference.pth` | Flat `{param_name: tensor}` dict (same data as `model_state_dict`, unwrapped) | **Inference** — required by both `generate.py` and `generate_new.py` |
| `float_stepNNNNNNN_trainable.pth` | `{step, trainable_state_dict}` — only FMT + `audio_encoder.audio_projection` params | Debugging / disk-efficient snapshots. **Not usable for inference** (missing frozen motion AE weights) |

> **Key rule:** `generate.py` and `generate_new.py` both iterate `model.named_parameters()` and
> do a direct key lookup in the checkpoint dict. This requires the checkpoint to be a **flat**
> `{param_name: tensor}` dict. The plain `.pth` has nested keys so every lookup misses silently —
> the model will run with random weights and produce garbage output. Always use `_inference.pth`.

---

## generate.py — standard inference

Use when your checkpoint's motion autoencoder is correctly initialized.

```bash
cd /mnt/data/CustomizableTalkingPortraits/FLOAT

python generate.py \
  --ref_path   /path/to/face_image.png \
  --aud_path   /path/to/audio.wav \
  --ckpt_path  exps/with_plain_lia_no_extra_loss_precomputed_latents_v1/checkpoints/float_final_inference.pth \
  --emo        happy \
  --nfe        10 \
  --seed       25 \
  --a_cfg_scale 2.0 \
  --e_cfg_scale 1.0 \
  --res_video_path ./results/output.mp4
```

**Arguments:**

| Argument | Required | Notes |
|---|---|---|
| `--ref_path` | Yes | Source face image (PNG/JPG). Will be auto-cropped unless `--no_crop` is set. |
| `--aud_path` | Yes | Audio file (WAV, 16 kHz recommended). |
| `--ckpt_path` | Yes | Must be `*_inference.pth`. |
| `--emo` | **No** | One of: `angry disgust fear happy neutral sad surprise`. Optional — see note below. |
| `--nfe` | No | Number of ODE steps (default: 10). Higher = slower but smoother. |
| `--seed` | No | Random seed for reproducibility (default: 25). |
| `--a_cfg_scale` | No | Audio CFG guidance scale (default: 2.0). |
| `--e_cfg_scale` | No | Emotion CFG guidance scale (default: 1.0). |
| `--no_crop` | No | Skip face detection/crop. See note below. |
| `--res_video_path` | No | Output path. Auto-named with timestamp if omitted. |
| `--res_dir` | No | Output directory when `--res_video_path` is omitted (default: `./results`). |

---

## generate_new.py — inference with LIA checkpoint override

Use when your FLOAT checkpoint was saved with a randomly-initialized motion autoencoder
(e.g., early training run where `--motion_ae_ckpt_path` was not set correctly).
`--lia_ckpt_path` overwrites the motion AE weights after loading `--ckpt_path`.

```bash
cd /mnt/data/CustomizableTalkingPortraits/FLOAT

python generate_new.py \
  --ref_path      /path/to/face_image.png \
  --aud_path      /path/to/audio.wav \
  --ckpt_path     exps/with_plain_lia_no_extra_loss_precomputed_latents_v1/checkpoints/float_final_inference.pth \
  --lia_ckpt_path ../LIA/checkpoints/vox.pt \
  --emo           happy \
  --nfe           10 \
  --seed          25 \
  --a_cfg_scale   2.0 \
  --e_cfg_scale   1.0 \
  --res_video_path ./results/output_fixed.mp4
```

**Extra argument:**

| Argument | Required | Notes |
|---|---|---|
| `--lia_ckpt_path` | No | Path to a clean LIA checkpoint. Overwrites motion AE weights post-load. Accepts three formats — auto-detected: **(1)** `*_inference.pth` with `motion_autoencoder.*` keys, **(2)** LIA training checkpoint with a `gen` key, **(3)** standalone flat-dict LIA export. |

All other arguments are identical to `generate.py`.

---

## `--emo` — emotion override (optional)

`--emo` is **not required**. The model has two modes:

**Without `--emo` (automatic):**
A frozen `Wav2Vec2ForSpeechClassification` model (`Audio2Emotion`) runs on your audio and produces a soft 7-class emotion probability vector, e.g. `[0.02, 0.01, 0.01, 0.85, 0.05, 0.04, 0.02]` for clearly happy speech. The model uses whatever emotion it detects in the audio.

**With `--emo happy` (forced override):**
`Audio2Emotion` is bypassed entirely. A hard one-hot vector is injected instead: `[0,0,0,1,0,0,0]`. This overrides the audio's natural emotion with your chosen target, regardless of what the speaker actually sounds like.

`--e_cfg_scale` controls how strongly the emotion vector steers the ODE velocity field (classifier-free guidance). Set it to `0.0` to suppress emotion conditioning completely.

**When to use which:**
- Audio matches the intended emotion → omit `--emo`, let it auto-detect.
- Audio emotion is ambiguous, quiet, or you want to experiment → pass `--emo`.
- The two wav2vec models used here are independent: `wav2vec2-base-960h` extracts speech audio features for lip sync; `wav2vec-english-speech-emotion-recognition` is the separate emotion classifier used only when `--emo` is not given.

---

## `--no_crop` — when to skip the face crop

**Without `--no_crop` (default):**
`generate.py` runs an inline face detection and crop on your image using `face_alignment`. It resizes the image to 360px height, detects the face bounding box, computes a square crop centred on the face with `max(bbox_h, bbox_w) * 1.6` padding, then resizes to `input_size`.

**With `--no_crop`:**
The image is passed directly to the model without any spatial transform. Use this when your image is already correctly cropped and aligned.

**Relation to the `Preprocessing/` pipeline:**
The inline crop in `generate.py` is a simplified single-image version of `Preprocessing/crop_512/crop_512.py`. They use the same `face_alignment` library but work differently:

| | `generate.py` inline crop | `Preprocessing/crop_512/crop_512.py` |
|---|---|---|
| Input | Single image | Video clip / sequence of frames |
| Method | Detect → square crop centred on face | Track face trajectories across all frames, union bboxes per trajectory |
| Padding | `max(bsh, bsw) * 1.6` square | Aspect-preserving with configurable `--increase` area |
| Output | Resized numpy array | Cropped video via ffmpeg |
| Purpose | Quick single-shot inference | Consistent temporal crop for training data |

If you're using frames that were already processed through the Preprocessing pipeline they are already 512×512 aligned — use `--no_crop`. For a raw photo or an unaligned frame, omit `--no_crop` so the inline crop runs.

---

## Which checkpoint to use for `--ckpt_path`

```
exps/<exp_name>/checkpoints/
├── float_step0010000.pth            ← training resume only
├── float_step0010000_inference.pth  ← USE THIS for --ckpt_path
├── float_step0010000_trainable.pth  ← debugging only, not for inference
├── ...
├── float_final.pth
├── float_final_inference.pth        ← USE THIS for final model inference
└── float_final_trainable.pth
```

---

## LIA checkpoint formats (for `--lia_ckpt_path`)

| Format | How to identify | Example source |
|---|---|---|
| Format 1 | Flat dict with keys starting `motion_autoencoder.` | `*_inference.pth` from this project |
| Format 2 | Top-level key `gen` exists | LIA training checkpoint (`torch.save({'gen': ...})`) e.g. `vox.pt` |
| Format 3 | Flat dict, no `gen` key, no `motion_autoencoder.` prefix | Standalone exported autoencoder |
