# Repository Overview

This document describes every file present in the **FLOAT** repository — an ICCV 2025 audio-driven talking portrait video generation project based on flow matching.

---

## Documentation Files

### `README.md`
The main project README. Covers:
- Project title and abstract: FLOAT generates temporally consistent talking-portrait videos driven by audio, using a flow matching generative model and an orthogonal motion latent space.
- Authors and project page link.
- Video generation results.
- Getting-started guide (Conda environment setup, PyTorch installation, checkpoint download, inference commands).
- License notice (CC BY-NC-ND 4.0 — non-commercial research use only).
- Citation (BibTeX for ICCV 2025 paper).
- Related works and acknowledgements.

### `INFERENCE_GUIDE.md`
A detailed inference reference guide. Covers:
- **Checkpoint types** saved by `train.py`: plain `.pth` (training resume), `_inference.pth` (flat param→tensor dict required for generation), and `_trainable.pth` (debug snapshots).
- **`generate.py`** argument table and usage examples (standard inference with emotion from audio or forced emotion override via `--emo`).
- **`generate_new.py`** argument table and usage examples (adds `--lia_ckpt_path` to overwrite motion autoencoder weights post-load; useful when a training run saved with a randomly-initialized motion AE).
- Explanation of the `--emo` flag (automatic vs. forced emotion), `--e_cfg_scale`, and `--no_crop`.
- Three supported LIA checkpoint formats and how each is auto-detected.

### `LICENSE.md`
Full text of the **Creative Commons Attribution-NonCommercial 4.0 International** (CC BY-NC 4.0) public license. The code and model weights may only be used for non-commercial (research) purposes. Commercial inquiries should be directed to daniel@deepbrain.io.

> **Note:** The README references CC BY-NC-**ND** 4.0 (no derivatives), while the `LICENSE.md` file heading reads CC BY-NC 4.0. These differ in whether derivative works are permitted. Refer to `LICENSE.md` for the exact binding license terms.

### `float_architecture_flow.md`
An in-depth technical document describing the FLOAT model architecture and data flow:
- **Directory structure** of `FLOAT/models/` (BaseModel, Wav2Vec2 backbone, Audio2Emotion, FlowMatchingTransformer, Motion Autoencoder/Generator, StyleDecoder, FLOAT main class, FLOAT_precomputed optimized class).
- **Audio processing pipeline**: how 2-second audio chunks are extracted and fed through Wav2Vec2 (12 layers × 768 = 9216-dim features) in the original on-the-fly training approach vs. the offline precomputed approach.
- **Grand call stack**: step-by-step execution order from `python train_precomputed.py` through dataset init, model init, training loop, FMT forward pass, and loss back-propagation.
- **`audio_projection` layer**: why only the frozen Wav2Vec2 half is precomputed and the trainable linear projection still runs every batch.
- **Context & interpolation splicing**: how perfect global context is achieved by precomputing over the entire audio file.
- **Inference comparison**: shared pipeline for both `generate.py` and `generate_new.py` and what makes each script different.

---

## Python Package Init

### `__init__.py`
Empty module init that makes the project root a proper Python package so sub-modules can be imported with fully-qualified paths (e.g., `from FLOAT.models.float.generator import Generator`).

---

## Shell Scripts

### `environments.sh`
One-command environment setup script:
- Installs PyTorch 2.0.1, torchvision 0.15.2, and torchaudio 2.0.2 (CUDA 11.8 wheels).
- Installs all Python dependencies from `requirements.txt`.

### `download_checkpoints.sh`
Checkpoint download helper:
- Installs `gdown`.
- Downloads `float.pth` from Google Drive (file ID `1rvWuM12cyvNvBQNCLmG4Fr2L1rpjQBF0`).
- Moves the downloaded file into the `checkpoints/` directory.

---

## Configuration

### `requirements.txt`
Python package dependencies (non-torch):
| Package | Version |
|---|---|
| pyyaml | latest |
| opencv-python | latest |
| pandas | latest |
| tqdm | latest |
| matplotlib | latest |
| flow-vis | latest |
| librosa | latest |
| transformers | 4.30.2 |
| albumentations | 1.4.15 |
| albucore | 0.0.16 |
| torchdiffeq | 0.2.5 |
| timm | 1.0.9 |
| face_alignment | 1.4.1 |
| av | 12.0.0 |

---

## Inference Scripts

### `generate.py`
Standard inference entry point. Key classes and responsibilities:

- **`DataProcessor`**: Handles image and audio preprocessing.
  - `process_img()`: Detects the face bounding box via `face_alignment`, computes a square crop centred on the face with `max(bbox_h, bbox_w) * 1.6` padding, and resizes to `input_size`.
  - `default_img_loader()`: Loads an image file and converts BGR → RGB.
  - `default_aud_loader()`: Loads a WAV file with librosa and runs it through the Wav2Vec2FeatureExtractor preprocessor.
  - `preprocess()`: Orchestrates the above into a `{'s', 'a', 'p', 'e'}` data dict.

- **`InferenceAgent`**: Manages the full inference lifecycle.
  - `load_model()`: Instantiates the `FLOAT` model.
  - `load_weight()`: Loads a flat `_inference.pth` checkpoint; skips Wav2Vec2 keys (loaded from pretrained dir at init).
  - `save_video()`: Writes the generated frame tensor to a temporary MP4 file and muxes in the original audio with ffmpeg.
  - `run_inference()`: End-to-end pipeline — preprocess → `FLOAT.inference()` → save video.

- **`InferenceOptions`**: Extends `BaseOptions` with CLI arguments: `--ref_path`, `--audio_path`, `--emo`, `--no_crop`, `--res_video_path`, `--ckpt_path`, `--res_dir`.

### `generate_new.py`
Extended inference script, functionally identical to `generate.py` but adds `--lia_ckpt_path` support. After loading the primary FLOAT checkpoint it can overwrite only the motion autoencoder weights from a separately provided LIA checkpoint. Auto-detects three LIA checkpoint formats:
1. Full FLOAT `_inference.pth` (keys starting with `motion_autoencoder.`).
2. LIA training checkpoint (top-level `gen` key).
3. Standalone flat-dict LIA export.

Useful for salvaging early training runs where `--motion_ae_ckpt_path` was not set correctly.

---

## Training Scripts

All four training scripts share the same high-level objective — training the **FlowMatchingTransformer (FMT)** with:
- **CFM Loss** (Conditional Flow Matching, Eq. 11 in the paper).
- **Velocity Consistency Loss** (L_vel, Eq. 12).

The trainable parameters are the FMT and `AudioEncoder.audio_projection`; the Motion Autoencoder, Wav2Vec2 backbone, and Audio2Emotion classifier are frozen.

### `train.py`
The original full training script. Processes raw WAV files on-the-fly during training: audio is sliced per batch and passed through the frozen Wav2Vec2 backbone on the GPU every step. Supports single-GPU and multi-GPU DDP training via `torchrun`.

### `train_metrics.py`
Variant of `train.py` that additionally computes and logs evaluation metrics during training (e.g., for tracking generation quality over time alongside standard losses).

### `train_precomputed_audio.py`
Optimized training script that bypasses the expensive Wav2Vec2 backbone during training. Audio features are precomputed offline once (stored as `.npz` files, key `'wa'`, shape `(T, 9216)`) and the DataLoader simply slices the required rows per batch. Passes the `is_precomputed=True` flag to `AudioEncoder` to skip the frozen backbone and feed the tensor directly to the trainable `audio_projection` layer.

### `train_precomputed_audio_metrics.py`
Combines the precomputed-audio optimization from `train_precomputed_audio.py` with the metrics logging from `train_metrics.py`.

---

## Model Inspection Notebooks / Scripts

### `inspect_model.py`
Command-line model architecture inspector. Uses `torchinfo` to print a layer-by-layer summary (input/output shapes, parameter counts, multiply-accumulate operations) for the Generator (Motion Autoencoder) and the FlowMatchingTransformer. Accepts `--input_size` and `--with_audio` flags.

### `inspect_model.ipynb`
Jupyter notebook version of `inspect_model.py` for interactive exploration of the model architecture.

### `visualize_model.ipynb`
Jupyter notebook for visualizing aspects of the FLOAT model (e.g., latent space, generated frames, or intermediate activations).
