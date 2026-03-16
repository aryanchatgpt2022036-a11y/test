# FLOAT Model Architecture and Data Flow

This document outlines the core architecture of the FLOAT model, explaining both the directory hierarchy and the exact step-by-step training flow—with a specific focus on how audio features are sliced and processed.

## 1. Directory Structure (`FLOAT/models/`)

The `FLOAT/models/` directory houses the core neural networks.

- `__init__.py`: Contains `BaseModel`, the parent class for FLOAT.
- `wav2vec2.py`: The frozen Wav2Vec2 feature extraction backbone.
- `wav2vec2_ser.py`: The frozen Audio2Emotion Wav2Vec2 classification backbone.
- **`float/`** (The core FLOAT implementation)
  - `FMT.py`: The FlowMatchingTransformer (the main generative engine).
  - `generator.py`: The frozen Motion Autoencoder (inherited from the LIA architecture).
  - `styledecoder.py`: The StyleDecoder block used inside `generator.py`.
  - `FLOAT.py`: The main unifying class that brings all components together.
  - `FLOAT_precomputed.py`: The optimized version designed to read precomputed neural features.

**Inference scripts** (`generate.py`, `generate_new.py`):
Both scripts wrap the same `FLOAT.py` model (not `FLOAT_precomputed.py`) and run full on-the-fly Wav2Vec2 inference — precomputed features are never used at generation time. The difference between the two scripts is covered in Section 5.

---

## 2. The Audio Processing Pipeline: Before vs. After

The most profound optimization in `FLOAT_precomputed.py` involves bypassing the heavy Wav2Vec2 audio encoders during the training loop. Below is exactly how the 2-second audio chunks are processed in both paradigms.

### The Wav2Vec2 Feature Format (12 Layers × 768 = 9216)

Wav2Vec2 is a 12-layer transformer. With `only_last_features=False` (the paper's default), **all 12 layers** are extracted for each frame:

```
layers 1–12: each outputs (T, 768)
→ stacked: (T, 12, 768)
→ reshaped: (T, 9216)
```

The `audio_projection` layer (`Linear(9216 → 512)`) then learns a weighted combination across all 12 levels of abstraction simultaneously. Early layers carry low-level acoustic cues (phoneme timing, speech energy, breathiness); later layers carry higher-level linguistic/prosodic content. Both matter for accurate facial animation.

> **Note:** The `--only_last_features` flag (default: False) switches to 768-dim and should **not** be used unless re-running step 5b precomputation to match.

### The Original Approach (On-The-Fly Processing)

In original `train.py`, audio is extracted from raw `.wav` files _during_ the training step.

1. **Random Start Selection**: `FLOATDataset` randomly selects a starting frame offset, e.g., Frame `100`.
2. **Audio Sample Slicing**: To get exactly 2 seconds (50 frames) of audio, it calculates the raw audio indices using `drive_start * samples_per_frame` (where `samples_per_frame = 16000Hz / 25fps = 640`).
   - Slices from sample `100 * 640 = 64,000` to sample `150 * 640 = 96,000`.
3. **Neural Extraction**: It passes those **32,000 raw audio samples** through the frozen `Wav2VecModel` running on the GPU.
4. **Resampling to Match Frames**: The raw Wav2Vec2 features do not perfectly match the 25fps video framerate natively. The model applies a mathematical `linear_interpolation` to forcefully stretch/squash the features into exactly 50 feature vectors.
5. **Layer Stacking**: All 12 hidden layer outputs are stacked → shape `(50, 9216)`, then passed to `audio_projection`.

### The New Approach (Offline Precomputation)

In `train_precomputed_audio.py`, the heavy `Wav2VecModel` is entirely bypassed during training.

1. **Offline Precomputation (Run Once)**: `precompute_wav2vec2.py` loads the _entire_ audio track. It passes the full audio into `Wav2VecModel` with `output_hidden_states=True`, stacks all 12 layer outputs, and reshapes to `(T, 9216)` — one row per video frame. Saved as a `.npz` with key `'wa'`.
2. **One-to-One Mapping**: Because this matrix was interpolated across the entire video, **Row 0 corresponds exactly to video frame 0, and Row 100 to video frame 100.**
3. **Random Start Selection**: Exactly as before, `FLOATDataset` randomly selects a starting frame offset, e.g., Frame `100`.
4. **Direct Matrix Slicing**: Instead of doing sample math and running a neural network, the DataLoader simply slices: `clip_wa = wa_full[100:150]`. Returns the same `(50, 9216)` tensor without any GPU computation.

---

## 3. The Grand Call Stack: Execution Flow

Here is the exact sequence of events from the moment `python train_precomputed.py` is invoked:

1. **Initialization (`train_precomputed.py`)**
   - PyTorch initializes the dataset: `FLOATDataset.__init__`
   - PyTorch instantiates the main model: `model = FLOAT(opt)`
   - `FLOAT.__init__` (in `FLOAT_precomputed.py`) mounts all sub-components (`motion_autoencoder`, `audio_encoder`, `emotion_encoder`, `fmt`).
   - The PyTorch Optimizer is attached **only** to the weights inside `self.fmt` and `self.audio_encoder.audio_projection`.

2. **The Training Loop (`training_step()`)**
   For every single batch of data, the following happens strictly in this order:
   - **Get Tensors**: The dictionary containing the video frames, precomputed audio (`wa`), precomputed emotion (`we`), and reference image latents (`x_1`, `wr`) is fetched from the dataloader.
   - **Audio Encode**: `model.audio_encoder(wa)` is called. The new `is_precomputed=True` flag skips the frozen Wav2Vec2 backbone and passes the precomputed tensor straight into the trainable Linear Projection.
   - **Construct Flow Path**: The straight-line Optimal Transport path `x_t = (1-t)*x_0 + t*x_1` is created.
   - **Call the FMT**: `model.fmt(t, x_t, wa, wr, we...)` is called, jumping into `FMT.py -> FlowMatchingTransformer.forward()`.

3. **Inside the FlowMatchingTransformer (`FMT.py -> forward()`)**
   - **Timestep Encode**: The random diffusion timestep `t` is passed into `t_embedder`.
   - **Condition Concatenation**: `[wr, wa, we]` are stacked end-to-end to form `c`.
   - **Condition Projection**: `c` is passed through a dense linear layer (`self.c_embedder`) to merge the identity, audio, and emotion into a unified sequence embedding.
   - **Timestep Merge**: `c = t + c`
   - **Transformer Blocks**: The noisy video `x_t` and unified condition `c` flow through every `FMTBlock` in the network.
   - **AdaLN (Scale and Shift)**: _INSIDE_ every single block, `c` passes through the `adaLN_modulation` Linear Layer. This layer projects `c` into 6 distinct vectors: scale, shift, and gate for both the attention and MLP layers. `x_t` is then mathematically stretched (`x * (1+scale)`) and shifted (`+ shift`) by these values to violently steer the generated movement.
   - **Decoder**: The final block outputs `v_pred`, the predicted physical layout of the final generated frame.

4. **Loss Calculation**
   - Loss gradients flow backwards through `fmt` and `audio_projection`, updating their trained weights to draw the generated frames closer to the target velocity.

---

## 4. The L + L' Audio Interpolation Math & Linear Projections

This section clarifies two advanced, subtle mechanics regarding how the architecture explicitly handles audio vectors vs. training layers.

### The Role of the `audio_projection` Layer

Why don't we precompute the _entire_ `audio_encoder(wa)`? Because the `AudioEncoder` class is built of two halves:

1. **The Frozen Half (`Wav2Vec2`)**: The massive CNN+transformer backbone. It never updates its weights. We precompute this perfectly offline to save GPU compute. Output: `(T, 9216)` — 12 layers × 768.
2. **The Trainable Half (`audio_projection`)**: A small network (`Linear(9216→512) → LayerNorm → SiLU`) that actually **learns** how to translate raw 9216-D "speech" features into `dim_w=512` "mouth movement" vectors during training.

If we precomputed the second half, the model could no longer learn how to animate speech. Thus, `train_precomputed_audio.py` skips the frozen half using `is_precomputed=True`, but pipes the loaded `(T, 9216)` tensor directly through the trainable `audio_projection` network every single batch.

### Perfect Context & Interpolation Splicing

Wav2Vec2 has a limited receptive field. In the original code, the dataloader sliced BOTH the `L` driving frames (50) and `L'` previous context frames (10), concatenated them into 60 frames, and passed them simultaneously to Wav2Vec2. This gave Wav2Vec2 slightly more edge context before it applied `linear_interpolation` to forcefully stretch the raw samples into a `(60, 9216)` matrix.

The new Offline Precomputation approach completely improves on this:

1. **Perfect Context**: We pass the _entire duration_ of the audio file into Wav2Vec2 all at once offline. The network sees all context — past, present, and future — for the entire video clip.
2. **Global Integration**: We apply `seq_len = total_frames` to the output. Every single frame is uniformly and perfectly spaced across the entire video.
3. **Data Splice Pipeline**: During training, the dataloader simply slices `L` (driving) and `L'` (prev) rows out of the perfectly-interpolated `(T, 9216)` matrix independently. When `is_precomputed=True` is triggered, `AudioEncoder.forward()` re-glues them (`torch.cat([prev_wa, clip_wa], dim=1)`) into `(B, 60, 9216)` and passes through the trainable `audio_projection` layer identically to classical training.

---

## 5. Inference: `generate.py` vs `generate_new.py`

Both scripts generate a talking portrait video from a reference image and audio file. **Neither uses precomputed features** — they both run full on-the-fly Wav2Vec2 inference through `FLOAT.py` (not `FLOAT_precomputed.py`). The precomputed pipeline is a training-only optimization.

### Shared Pipeline (both scripts)

```
ref_path (image) ──► DataProcessor.preprocess()
                          │
                          ├─ Face detect + crop (unless --no_crop)
                          ├─ Resize to input_size × input_size
                          └─ Normalize to [-1, 1]  →  source tensor (1, 3, H, W)

audio_path (WAV) ──► librosa.load() → Wav2Vec2FeatureExtractor normalize
                          └─ full audio tensor (1, N_samples)

FLOAT.inference({'s': source, 'a': full_audio})
    │
    ├─ encode_image_into_latent(source) → s_r (appearance), r_s_lambda, s_r_feats
    ├─ direction(r_s_lambda) → wr  (reference motion latent)
    ├─ AudioEncoder.inference(full_audio, seq_len=T) → wa (T, 512)
    │     └─ full Wav2Vec2 runs here (12 layers → 9216 → audio_projection → 512)
    ├─ Audio2Emotion.predict_emotion(full_audio) → we (1, 7)
    │
    └─ FLOAT.sample() — chunk-by-chunk ODE:
          for each 50-frame chunk:
              x0 ~ N(0,I)  →  ODE (nfe Euler steps)  →  x1_pred (motion latents)
          → decode_latent_into_image(s_r, s_r_feats, x1_pred)
          → d_hat: (T, 3, H, W) frames in [-1, 1]

save_video(d_hat) → ffmpeg mux with original audio → .mp4
```

### `generate.py` — Original Script

- Loads `FLOAT.py` model only (no LIA checkpoint override)
- `load_weight()` loads FLOAT checkpoint (flat `_inference.pth` dict)
- Wav2Vec2 weights are skipped during checkpoint loading (loaded from pretrained dir at model init)
- No `--lia_ckpt_path` argument — motion AE weights must already be correct in the checkpoint

### `generate_new.py` — Extended Script

Identical pipeline, but adds one extra capability:

- **`--lia_ckpt_path`** argument: after loading the FLOAT checkpoint, it **overwrites the motion autoencoder weights** from a separate LIA checkpoint
- Handles 3 LIA checkpoint formats automatically (full FLOAT, LIA training `.pt` with `gen` key, standalone flat export)
- Purpose: salvages checkpoints that were accidentally saved without correct motion AE weights (e.g., the v1 training run where LIA weights were not included in the save)

**Use `generate_new.py`** for all checkpoints trained with `train_precomputed_audio.py` where `--motion_ae_ckpt_path` was the LIA `.pt` file (rather than a full prior FLOAT checkpoint that included motion AE weights).

---
