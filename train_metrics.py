"""
FLOAT Training Script — Flow Matching Transformer (FMT)
=======================================================

Implements training for the FlowMatchingTransformer (FMT) described in:

    "FLOAT: Generative Motion Latent Flow Matching for Audio-driven Talking Portrait"
    Ki et al., ICCV 2025 (ArXiv 2412.01064)

Core training objectives (Sec 3.3):
    - Conditional Flow Matching (CFM) Loss  — Eq. 11
    - Velocity Consistency Loss (L_vel)     — Eq. 12

The FMT learns a velocity field v_theta that transports samples from a
Gaussian prior x_0 ~ N(0,I) to the data distribution x_1 along the
Optimal Transport (OT) path: x_t = (1-t)*x_0 + t*x_1.

Trainable components:
    - FlowMatchingTransformer (FMT)          — the core velocity predictor
    - AudioEncoder.audio_projection          — linear projection after frozen Wav2Vec2

Frozen components:
    - Motion Autoencoder - LIA (Generator)         — pretrained image <-> motion latent codec
    - Wav2Vec2 backbone                      — pretrained audio feature extractor
    - Audio2Emotion (Wav2Vec2ForSpeechClassification) — pretrained emotion classifier

Usage:
    # Smoke test with dummy data (shape verification, no real data needed)
    python train.py --use_dummy_data --input_size 256 --batch_size 2 --epochs 1

    # Single-GPU training at 256x256
    python train.py --data_root ../Data --datasets HDTF --input_size 256 \\
        --motion_ae_ckpt_path /path/to/lia_256.pth --batch_size 4

    # Single-GPU training at 512x512
    python train.py --data_root ../Data --datasets HDTF --input_size 512 \\
        --motion_ae_ckpt_path ./checkpoints/float.pth --batch_size 4

    # Multi-GPU DDP training
    torchrun --nproc_per_node=2 train.py --data_root ../Data --datasets HDTF RAVDESS \\
        --input_size 512 --motion_ae_ckpt_path ./checkpoints/float.pth --batch_size 4
"""

import os
import sys
import math
import time
import glob
import re
import random
import json
import logging
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import wandb
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import autocast, GradScaler

import librosa
import soundfile as sf
import cv2
import torchvision
from tqdm import tqdm

from models.float.FLOAT import FLOAT, AudioEncoder, Audio2Emotion
from models.float.FMT import FlowMatchingTransformer
from models.float.generator import Generator
from options.base_options import BaseOptions


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                       TRAINING OPTIONS                              ║
# ╚══════════════════════════════════════════════════════════════════════╝

class TrainOptions(BaseOptions):
    """
    Extends BaseOptions with training-specific hyperparameters.

    Inherits all model architecture args from BaseOptions (dim_w, dim_a, dim_h,
    dropout probs, FMT depth/heads, ODE params, etc.) and adds training loop,
    optimizer, data, and checkpointing arguments.
    """

    def initialize(self, parser):
        super().initialize(parser)

        # ---- Training hyperparameters ----
        parser.add_argument('--batch_size', type=int, default=8,
                            help='Per-GPU batch size (paper Sec 5.2: 8)')
        parser.add_argument('--learning_rate', type=float, default=1e-5,
                            help='Peak learning rate (paper Sec 5.2: 1e-5)')
        parser.add_argument('--total_steps', type=int, default=200000,
                            help='Total training steps (paper Sec 5.2: 2,000k on single A100)')
        parser.add_argument('--warmup_steps', type=int, default=0,
                            help='(unused — paper Sec 5.2 uses constant LR with no warmup or decay)')
        parser.add_argument('--weight_decay', type=float, default=0.0,
                            help='Weight decay (paper uses Adam with no explicit wd)')
        parser.add_argument('--lambda_ot', type=float, default=1.0,
                            help='Weight for OT flow matching loss L_OT (Eq. 11)')
        parser.add_argument('--lambda_vel', type=float, default=1.0,
                            help='Weight for velocity consistency loss L_vel (Eq. 12)')

        # ---- Data ----
        parser.add_argument('--data_root', type=str, default='../Data',
                            help='Root directory containing dataset folders')
        parser.add_argument('--datasets', nargs='+', default=['HDTF', 'RAVDESS'],
                            choices=['HDTF', 'RAVDESS'],
                            help='Datasets to train on (paper Sec 5.1: FLOAT trained on HDTF+RAVDESS only; VFHQ excluded — no synced audio)')
        parser.add_argument('--png_subdir', type=str, default='cropped_512_png',
                            help='Subdirectory under each dataset containing PNG frame folders')
        parser.add_argument('--audio_subdir', type=str, default='audio_16khz',
                            help='Subdirectory under each dataset containing WAV audio files')
        parser.add_argument('--latent_subdir', type=str, default='motion_latents_512',
                            help='Subdirectory under each dataset containing precomputed .npy '
                                 'motion latents (output of step_4 precompute script).')
        parser.add_argument('--num_workers', type=int, default=8,
                            help='DataLoader worker processes')
        parser.add_argument('--train_ratio', type=float, default=0.9,
                            help='Train/val split ratio (first N%% = train)')

        # ---- Checkpointing & Logging ----
        parser.add_argument('--save_dir', type=str, default='./exps',
                            help='Root directory for experiment outputs')
        parser.add_argument('--exp_name', type=str, default='float_train',
                            help='Experiment name (subdirectory under save_dir)')
        parser.add_argument('--save_interval', type=int, default=10000,
                            help='Save checkpoint every N global steps')
        parser.add_argument('--display_freq', type=int, default=5000,
                            help='Run validation and log test metrics every N global steps')
        parser.add_argument('--video_freq', type=int, default=20000,
                            help='Generate and log a sample video every N global steps (0 to disable)')
        parser.add_argument('--resume_path', type=str, default=None,
                            help='Path to checkpoint to resume training from')
        parser.add_argument('--motion_ae_ckpt_path', type=str, default=None,
                            help='Path to frozen motion autoencoder checkpoint '
                                 '(LIA@256 or float.pth@512)')

        # ---- Modes ----
        parser.add_argument('--use_dummy_data', action='store_true',
                            help='Use random tensors for shape verification (no real data)')
        parser.add_argument('--fp16', action='store_true',
                            help='Enable mixed precision training (torch.cuda.amp)')

        # ---- Weights & Biases ----
        parser.add_argument('--wandb_entity', type=str, default='CTP_AP',
                            help='Wandb entity (username or team name)')
        parser.add_argument('--wandb_project', type=str, default='FLOAT_Training',
                            help='Wandb project name')
        parser.add_argument('--wandb_api_key', type=str, default=None,
                            help='Wandb API key (optional, can also use WANDB_API_KEY env var)')
        parser.add_argument('--wandb_run_id', type=str, default=None,
                            help='Wandb run ID to resume (optional, auto-loaded from checkpoint if available)')

        # ---- Evaluation metric external models ----
        parser.add_argument('--arcface_ckpt_path', type=str, default=None,
                            help='Path to ArcFace checkpoint for CSIM metric. '
                                 'Accepts .onnx (insightface buffalo_l) or .pth (w600k_r50). '
                                 'If None, CSIM is skipped.')
        parser.add_argument('--syncnet_ckpt_path', type=str, default=None,
                            help='Path to SyncNet checkpoint (.pth) for LSE-D / LSE-C metrics. '
                                 'Compatible with Wav2Lip/SyncNet_color. '
                                 'If None, LSE metrics are skipped.')
        parser.add_argument('--fid_accum_freq', type=int, default=50000,
                            help='Accumulate Inception features and compute FID every N global steps. '
                                 'FID needs 2048+ frames for statistical reliability. '
                                 'With 4 clips x 50 frames per val call and display_freq=5000, '
                                 'fid_accum_freq=50000 → FID computed every ~10 val calls. '
                                 'Set to 0 to disable FID.')

        return parser


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                          DATASETS                                   ║
# ╚══════════════════════════════════════════════════════════════════════╝

class FLOATDataset(Dataset):
    """
    Real dataset for FLOAT training.

    Loads preprocessed PNG frames and 16 kHz WAV audio from the directory
    structure produced by the preprocessing pipeline:

        {data_root}/{dataset}/{png_subdir}/{video_folder}/0000000.png, ...
        {data_root}/{dataset}/{audio_subdir}/{base_name}.wav

    Each __getitem__ returns one training sample consisting of:
        - source:           (3, H, W)        — identity reference frame
        - driving:          (L, 3, H, W)     — L=50 consecutive driving frames (for display)
        - prev_frames:      (L', 3, H, W)    — zeros placeholder (latents used instead)
        - clip_audio:       (clip_samples,)   — normalized audio waveform for the driving chunk
        - prev_audio:       (prev_samples,)   — normalized audio for the previous context
        - has_prev:         bool              — whether real previous context exists
        - driving_latents:  (L, dim_w)        — precomputed motion latents for driving frames
        - prev_latents:     (L', dim_w)       — precomputed motion latents for prev frames
        - source_latent:    (dim_w,)          — precomputed motion latent for source frame

    Resolution is controlled by opt.input_size (supports 256 and 512).
    Frames are resized to (input_size, input_size) if they differ.
    """

    def __init__(self, opt, split='train', load_frames=True):
        super().__init__()
        self.opt = opt
        self.load_frames = load_frames
        self.input_size = opt.input_size
        self.num_frames_for_clip = int(opt.wav2vec_sec * opt.fps)   # Default: 2*25 = 50
        self.num_prev_frames = int(opt.num_prev_frames)             # Default: 10
        self.fps = opt.fps                                          # Default: 25.0
        self.sampling_rate = opt.sampling_rate                      # Default: 16000
        self.samples_per_frame = self.sampling_rate / self.fps      # 16000/25 = 640.0
        self.latent_subdir = getattr(opt, 'latent_subdir', 'motion_latents_512')

        # Minimum frames required: 1 source + L driving
        self.min_frames = self.num_frames_for_clip + 1

        # ---- Discover all video clips across specified datasets ----
        # Split each dataset independently (matching LIA's per-dataset 90/10 split),
        # then combine. This ensures the same videos end up in train vs test
        # regardless of which datasets are selected.
        self.clips = []  # List of (video_folder_path, latent_path, audio_path, num_frames)

        for dataset_name in opt.datasets:
            png_dir = os.path.join(opt.data_root, dataset_name, opt.png_subdir)
            audio_dir = os.path.join(opt.data_root, dataset_name, opt.audio_subdir)
            latent_dir = os.path.join(opt.data_root, dataset_name, self.latent_subdir)

            if not os.path.isdir(png_dir):
                print(f"  [WARNING] PNG directory not found: {png_dir}, skipping.")
                continue
            if not os.path.isdir(audio_dir):
                print(f"  [WARNING] Audio directory not found: {audio_dir}, skipping.")
                continue

            all_vid_folders = sorted([
                d for d in os.listdir(png_dir)
                if os.path.isdir(os.path.join(png_dir, d))
            ])

            # Collect all valid clips for THIS dataset first
            dataset_clips = []
            n_no_audio = 0
            n_no_latent = 0
            for vid_folder in all_vid_folders:
                vid_path = os.path.join(png_dir, vid_folder)
                frames = sorted(glob.glob(os.path.join(vid_path, '*.png')))
                n_frames = len(frames)

                if n_frames < self.min_frames:
                    continue

                # Map trajectory folder → audio file by stripping _trajN and _25FPS suffixes
                # e.g., "RD_Radio10_000_0_80_25FPS_traj0" → "RD_Radio10_000_0_80"
                base_name = re.sub(r'_traj\d+$', '', vid_folder)   # strip _traj0
                base_name = re.sub(r'_25FPS$', '', base_name)       # strip _25FPS
                audio_path = self._find_audio(audio_dir, base_name, vid_folder)

                if audio_path is None:
                    n_no_audio += 1
                    continue  # Skip if no matching audio found

                latent_path = os.path.join(latent_dir, vid_folder + '.npy')
                if not os.path.exists(latent_path):
                    n_no_latent += 1
                    continue  # Skip — no precomputed latent; run step_4 precompute first

                dataset_clips.append((vid_path, latent_path, audio_path, n_frames))

            if n_no_audio > 0:
                print(f"  [{dataset_name}] WARNING: {n_no_audio} clips skipped — no matching audio")
            if n_no_latent > 0:
                print(f"  [{dataset_name}] WARNING: {n_no_latent} clips skipped — no .npy latent "
                      f"(run step_4 precompute_motion_latents.py first)")

            # Per-dataset 90/10 split (same as LIA: sorted, first 90% = train)
            ds_split_idx = int(len(dataset_clips) * opt.train_ratio)
            if split == 'train':
                selected = dataset_clips[:ds_split_idx]
            else:
                selected = dataset_clips[ds_split_idx:]

            self.clips.extend(selected)
            print(f"  [{dataset_name}] {split}: {len(selected)}/{len(dataset_clips)} clips "
                  f"from {png_dir}")

        print(f"  [FLOATDataset] {split} split: {len(self.clips)} clips total, "
              f"input_size={self.input_size}, L={self.num_frames_for_clip}, "
              f"L'={self.num_prev_frames}")

    @staticmethod
    def _find_audio(audio_dir, base_name, vid_folder):
        """
        Try multiple naming patterns to find the audio file for a video.
        Returns the audio path if found, None otherwise.
        """
        candidates = [
            os.path.join(audio_dir, base_name + '.wav'),
            os.path.join(audio_dir, base_name + '_25FPS.wav'),
            os.path.join(audio_dir, vid_folder + '.wav'),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path

        # Glob fallback: find any WAV starting with the base name
        matches = glob.glob(os.path.join(audio_dir, base_name + '*.wav'))
        if matches:
            return sorted(matches)[0]

        return None

    def _load_frame(self, vid_path, frame_idx):
        """
        Load a single PNG frame, resize to input_size, normalize to [-1, 1].

        Returns:
            img: Tensor of shape (3, input_size, input_size) in [-1, 1]
        """
        frame_path = os.path.join(vid_path, f'{frame_idx:07d}.png')
        img = cv2.imread(frame_path)                                # Shape: (H_orig, W_orig, 3) BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)                  # Shape: (H_orig, W_orig, 3) RGB

        # Resize if actual resolution differs from target (supports 256/512)
        h, w = img.shape[:2]
        if h != self.input_size or w != self.input_size:
            interp = cv2.INTER_AREA if h > self.input_size else cv2.INTER_CUBIC
            img = cv2.resize(
                img, (self.input_size, self.input_size), interpolation=interp
            )
            # Log warning on first occurrence
            if not hasattr(self, '_resize_warned'):
                print(f"  [WARNING] Image {frame_path} is {h}x{w}, "
                      f"resized to {self.input_size}x{self.input_size}")
                self._resize_warned = True

        # Normalize to [-1, 1]: matches generate.py's A.Normalize(mean=0.5, std=0.5)
        # Equivalent: (pixel / 255.0 - 0.5) / 0.5 = pixel / 127.5 - 1.0
        img = img.astype(np.float32) / 127.5 - 1.0                 # Shape: (H, W, 3) float32 [-1, 1]
        img = torch.from_numpy(img).permute(2, 0, 1)               # Shape: (3, H, W)
        return img

    @staticmethod
    def _normalize_audio(waveform):
        """
        Apply Wav2Vec2-style normalization: zero mean, unit variance.
        Equivalent to Wav2Vec2FeatureExtractor.__call__() for a single sample.

        Args:
            waveform: numpy array of shape (T,) — raw audio samples

        Returns:
            normalized: numpy array of shape (T,) — normalized audio
        """
        mean = waveform.mean()
        var = waveform.var()
        return (waveform - mean) / (np.sqrt(var) + 1e-7)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        vid_path, latent_path, audio_path, n_frames = self.clips[idx]

        # ================================================================
        # Frame Selection
        # ================================================================

        # Random source frame (identity reference) — can be any frame from the video
        source_idx = random.randint(0, n_frames - 1)

        # Random starting position for L=50 driving frames
        max_start = n_frames - self.num_frames_for_clip             # Ensures L frames fit
        drive_start = random.randint(0, max_start)

        # Previous L'=10 context frames (autoregressive conditioning, Sec 3.3)
        prev_start = max(0, drive_start - self.num_prev_frames)
        actual_prev = drive_start - prev_start                      # 0 to L' actual frames
        has_prev = actual_prev > 0

        # ================================================================
        # Load Frames
        # ================================================================

        # Source frame (identity reference for w_r)
        source = self._load_frame(vid_path, source_idx)
        # source Shape: (3, input_size, input_size)

        # Driving frames (ground truth motion for x_1) — kept for log_val_images display
        # Skip loading during training (load_frames=False) to avoid 50 PNG reads per sample.
        # Only load when needed for visualization (test/val dataset with load_frames=True).
        if self.load_frames:
            driving = torch.stack([
                self._load_frame(vid_path, drive_start + i)
                for i in range(self.num_frames_for_clip)
            ])
        else:
            # Use a zero-cost placeholder — training_step never touches driving frames.
            # Avoids allocating ~150 MB of zeros per sample (50×3×512×512) in the
            # DataLoader workers, which previously caused RAM OOM kills.
            driving = torch.empty(0)
        # driving Shape: (L, 3, input_size, input_size) if load_frames else (0,)

        # [PRECOMPUTED] prev_frames images are no longer encoded on-the-fly;
        # motion latents are loaded from .npy below. prev_frames is kept as a
        # zeros placeholder so the DataLoader collation schema stays unchanged.
        # ── was: load actual frame images ──────────────────────────────────────────────────────
        # if has_prev:
        #     prev_list = [
        #         self._load_frame(vid_path, prev_start + i)
        #         for i in range(actual_prev)
        #     ]
        #     prev_frames = torch.stack(prev_list)
        #     if actual_prev < self.num_prev_frames:
        #         pad = torch.zeros(
        #             self.num_prev_frames - actual_prev, 3,
        #             self.input_size, self.input_size
        #         )
        #         prev_frames = torch.cat([pad, prev_frames], dim=0)
        # else:
        #     prev_frames = torch.zeros(
        #         self.num_prev_frames, 3, self.input_size, self.input_size
        #     )
        # ─────────────────────────────────────────────────────────────────────────────────
        # prev_frames is never accessed anywhere (training_step and log_val_images
        # both have this commented out — latents are used instead).
        # Using empty(0) avoids allocating ~30 MB of zeros per sample.
        prev_frames = torch.empty(0)
        # prev_frames Shape: (0,) — zero-cost placeholder

        # ================================================================
        # Load Precomputed Motion Latents from .npy
        # ================================================================
        # latents[i] = direction(fc(net_app(frame_i))) — shape (N_frames, dim_w)
        # Stored by step_4_float_only_precompute_motion_latents.
        latents = np.load(latent_path, mmap_mode='r')       # (N_frames, dim_w)
        dim_w   = latents.shape[1]

        # Source motion latent — wr for FMT conditioning
        source_latent = torch.from_numpy(latents[source_idx].copy()).float()
        # source_latent Shape: (dim_w,)

        # Driving motion latents — x_1 target distribution
        driving_latents = torch.from_numpy(
            latents[drive_start : drive_start + self.num_frames_for_clip].copy()
        ).float()
        # driving_latents Shape: (L, dim_w)

        # Previous-context motion latents — zero-padded on the left if needed
        if has_prev:
            prev_data = latents[prev_start : drive_start].copy()    # (actual_prev, dim_w)
            if actual_prev < self.num_prev_frames:
                pad = np.zeros(
                    (self.num_prev_frames - actual_prev, dim_w), dtype=np.float32
                )
                prev_data = np.concatenate([pad, prev_data], axis=0)  # (L', dim_w)
            prev_latents = torch.from_numpy(prev_data).float()
        else:
            prev_latents = torch.zeros(self.num_prev_frames, dim_w)
        # prev_latents Shape: (L', dim_w)

        # ================================================================
        # Load and Slice Audio
        # ================================================================

        # soundfile.read is ~10x faster than librosa.load for already-decoded WAV files
        # (no codec chain / resampling needed — preprocessing already converts to 16kHz WAV)
        waveform, file_sr = sf.read(audio_path, dtype='float32', always_2d=False)
        if file_sr != int(self.sampling_rate):
            # Fallback to librosa only if sample rate mismatch (should not happen in practice)
            waveform, _ = librosa.load(audio_path, sr=self.sampling_rate)
        # waveform Shape: (total_audio_samples,) — full audio for the video

        total_audio_samples = len(waveform)

        # Audio for driving frames (L frames = 2 seconds = 32000 samples at 16kHz/25fps)
        clip_audio_start = int(drive_start * self.samples_per_frame)
        clip_audio_end = int((drive_start + self.num_frames_for_clip) * self.samples_per_frame)
        expected_clip_samples = int(self.num_frames_for_clip * self.samples_per_frame)  # 32000

        clip_audio = waveform[clip_audio_start:min(clip_audio_end, total_audio_samples)]
        if len(clip_audio) < expected_clip_samples:
            clip_audio = np.pad(
                clip_audio,
                (0, expected_clip_samples - len(clip_audio)),
                mode='edge' if len(clip_audio) > 0 else 'constant'
            )
        clip_audio = clip_audio[:expected_clip_samples]
        # clip_audio Shape: (32000,) — exactly L frames worth of audio

        # Audio for previous context (L' frames = 0.4 seconds = 6400 samples)
        expected_prev_samples = int(self.num_prev_frames * self.samples_per_frame)  # 6400

        if has_prev:
            prev_audio_start = int(prev_start * self.samples_per_frame)
            prev_audio_end = int(drive_start * self.samples_per_frame)
            prev_audio = waveform[prev_audio_start:min(prev_audio_end, total_audio_samples)]
        else:
            prev_audio = np.zeros(1, dtype=np.float32)

        if len(prev_audio) < expected_prev_samples:
            prev_audio = np.pad(
                prev_audio,
                (0, expected_prev_samples - len(prev_audio)),
                mode='constant'
            )
        prev_audio = prev_audio[:expected_prev_samples]
        # prev_audio Shape: (6400,) — exactly L' frames worth of audio

        # Wav2Vec2-style normalization (zero mean, unit variance)
        clip_audio = self._normalize_audio(clip_audio)
        prev_audio = self._normalize_audio(prev_audio)

        # Convert to tensors
        clip_audio = torch.from_numpy(clip_audio.astype(np.float32))
        # clip_audio Shape: (32000,)
        prev_audio = torch.from_numpy(prev_audio.astype(np.float32))
        # prev_audio Shape: (6400,)

        return {
            'source':           source,           # (3, H, W) — identity reference frame
            'driving':          driving,           # (L, 3, H, W) — ground truth driving frames (display)
            'prev_frames':      prev_frames,       # (L', 3, H, W) — zeros placeholder
            'clip_audio':       clip_audio,        # (32000,) — normalized clip audio waveform
            'prev_audio':       prev_audio,        # (6400,) — normalized prev audio waveform
            'has_prev':         has_prev,           # bool — whether real prev context exists
            'driving_latents':  driving_latents,   # (L, dim_w) — precomputed motion latents
            'prev_latents':     prev_latents,      # (L', dim_w) — precomputed prev latents
            'source_latent':    source_latent,     # (dim_w,) — precomputed source latent
        }


class DummyFLOATDataset(Dataset):
    """
    Dummy dataset generating random tensors for shape verification and smoke testing.

    All tensors match the exact shapes expected by the FLOAT training pipeline.
    No real data, checkpoints, or preprocessing required.

    Usage:
        python train.py --use_dummy_data --input_size 256 --batch_size 2 --epochs 1
    """

    def __init__(self, opt, num_samples=200):
        super().__init__()
        self.input_size = opt.input_size
        self.num_frames_for_clip = int(opt.wav2vec_sec * opt.fps)   # 50
        self.num_prev_frames = int(opt.num_prev_frames)             # 10
        self.samples_per_frame = opt.sampling_rate / opt.fps        # 640.0
        self.num_samples = num_samples

        print(f"  [DummyFLOATDataset] {num_samples} synthetic samples, "
              f"input_size={self.input_size}, L={self.num_frames_for_clip}, "
              f"L'={self.num_prev_frames}")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        H = W = self.input_size
        L  = self.num_frames_for_clip               # 50
        Lp = self.num_prev_frames                    # 10
        clip_samples = int(L * self.samples_per_frame)   # 32000
        prev_samples = int(Lp * self.samples_per_frame)  # 6400

        dim_w = 512  # Motion latent dimension (matches opt.dim_w default)
        return {
            'source':           torch.randn(3, H, W),               # (3, H, W)
            'driving':          torch.randn(L, 3, H, W),            # (L, 3, H, W)
            'prev_frames':      torch.zeros(Lp, 3, H, W),           # (L', 3, H, W) — zeros placeholder
            'clip_audio':       torch.randn(clip_samples),           # (32000,)
            'prev_audio':       torch.randn(prev_samples),           # (6400,)
            'has_prev':         random.random() > 0.3,               # ~70% have prev context
            'driving_latents':  torch.randn(L, dim_w),               # (L, dim_w) — random dummy
            'prev_latents':     torch.zeros(Lp, dim_w),              # (L', dim_w) — zeros dummy
            'source_latent':    torch.randn(dim_w),                  # (dim_w,) — random dummy
        }


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                       ENCODING UTILITIES                            ║
# ╚══════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def encode_motion_latents(motion_ae, frames, device):
    """
    Encode image frames into orthogonal motion latent space (Eq. 8, Sec 3.1).

    The motion autoencoder's pipeline:
        image → EncoderApp → appearance h (512)
              → FC layers → motion coefficients alpha (dim_m=20)
              → Direction (QR orthogonal basis) → motion latent (dim_w=512)

    The Direction module (Eq. 8) uses QR decomposition to maintain an orthogonal
    basis Q, then projects: x = sum_i(alpha_i * Q_i) = alpha @ Q.T

    Args:
        motion_ae: Frozen Generator model (contains enc + dec with Direction)
        frames:    (B, T, 3, H, W) — batch of T image frames
        device:    Target CUDA device

    Returns:
        motion_latents: (B, T, dim_w) = (B, T, 512) — frame-wise motion latents
    """
    B, T, C, H, W = frames.shape                               # Shape: (B, T, 3, H, W)

    # Flatten batch and time for efficient encoding
    frames_flat = frames.reshape(B * T, C, H, W).to(device)    # Shape: (B*T, 3, H, W)

    # Step 1: Appearance encoder → style code (Sec 3.1)
    h, _ = motion_ae.enc.net_app(frames_flat)                   # Shape: (B*T, 512)

    # Step 2: FC layers → motion coefficients alpha
    alpha = motion_ae.enc.fc(h)                                 # Shape: (B*T, dim_m=20)

    # Step 3: Orthogonal projection via Direction (Eq. 8)
    # Direction: alpha → diag(alpha) @ Q.T → sum → motion latent
    x = motion_ae.dec.direction(alpha)                          # Shape: (B*T, dim_w=512)

    # Reshape back to batch + time dimensions
    motion_latents = x.reshape(B, T, -1)                        # Shape: (B, T, 512)

    return motion_latents


@torch.no_grad()
def encode_reference(motion_ae, source_frame, device):
    """
    Encode the identity reference frame into the reference motion latent w_r (Sec 3.2).

    w_r captures the identity-specific rest pose and serves as a conditioning
    signal for the FlowMatchingTransformer. It anchors the generated motion
    to the source identity's facial structure.

    Args:
        motion_ae:    Frozen Generator model
        source_frame: (B, 3, H, W) — source/reference image
        device:       Target CUDA device

    Returns:
        wr:        (B, dim_w) = (B, 512) — reference motion latent (identity anchor)
        s_r:       (B, 512) — source appearance embedding (for image decoding)
        s_r_feats: list of feature maps (for skip connections during decoding)
    """
    source_frame = source_frame.to(device)                      # Shape: (B, 3, H, W)

    # Encode source → appearance code + intermediate features
    s_r, _, s_r_feats = motion_ae.enc(source_frame, input_target=None)
    # s_r Shape:       (B, 512) — appearance style code
    # s_r_feats Shape: list of (B, C_i, H_i, W_i) feature maps for skip connections

    # Map appearance to motion coefficients for the reference pose
    s_r_lambda = motion_ae.enc.fc(s_r)                          # Shape: (B, dim_m=20)

    # Project onto orthogonal motion basis (Eq. 8) → reference motion latent w_r
    wr = motion_ae.dec.direction(s_r_lambda)                    # Shape: (B, dim_w=512)

    return wr, s_r, s_r_feats


def get_trainable_params(model):
    """
    Collect trainable parameters: FMT + AudioEncoder.audio_projection.

    Following the paper (Sec 4.1), only these components are trained:
        1. FlowMatchingTransformer — learns the conditional velocity field
        2. AudioEncoder.audio_projection — projects Wav2Vec2 features to dim_w

    Everything else is frozen:
        - Motion autoencoder (Generator) — pretrained face codec
        - Wav2Vec2 backbone — pretrained audio features
        - Audio2Emotion — pretrained emotion classifier

    Returns:
        List of nn.Parameter objects that require gradients
    """
    trainable = []
    trainable += list(model.fmt.parameters())
    trainable += list(model.audio_encoder.audio_projection.parameters())
    return trainable


def get_constant_lr_scheduler(optimizer):
    """
    Constant learning rate scheduler — strict paper replication (Sec 5.2).

    The FLOAT paper specifies only: Adam optimizer, lr=1e-5.
    No warmup, no decay. lr_lambda always returns 1.0 so the optimizer's
    initial lr is held constant throughout training.
    """
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                        TRAINING STEP                                ║
# ╚══════════════════════════════════════════════════════════════════════╝

def training_step(model, batch, opt, device, scaler=None):
    """
    Single training step implementing Conditional Flow Matching (Sec 4.2).

    This function implements the core training objective from the FLOAT paper:

        1. Encode ground-truth motion latents x_1 from driving frames (Eq. 8-9)
        2. Encode conditions: w_a (audio), w_r (reference), w_e (emotion)
        3. Sample flow timestep t ~ U(0,1) and noise x_0 ~ N(0,I)
        4. Construct OT interpolation: x_t = (1-t)*x_0 + t*x_1
        5. Predict velocity: v_theta = FMT(t, x_t, w_a, w_r, w_e)  (Sec 4.2)
        6. Losses (all norms are L1 — Sec 5.2):
           - L_OT  = ||v_t^{1:L} - u_t|| + ||v_t^{-L':0} - w_{r->D}^{-L':0}||  (Eq. 11)
           - L_vel  = ||Δv_t - Δu_t||   (temporal difference loss, Ref [75] MDM)  (Eq. 12)
           - L_total = λ_OT * L_OT + λ_vel * L_vel                                (Eq. 13)

    CFG training (Sec 4.2) is handled internally by FMT.forward() via
    sequence_embedder() which randomly zeros out w_a, w_r, w_e with
    configured dropout probabilities (0.1 for CFV; 0.5 for prev context).

    Args:
        model:  FLOAT model (wrapped in DDP or raw)
        batch:  Dict from DataLoader with frames and audio
        opt:    Training options namespace
        device: CUDA device
        scaler: GradScaler for fp16 (or None for fp32)

    Returns:
        loss:    Scalar tensor — total loss for backward pass
        metrics: Dict with individual loss values for logging
    """
    # Unwrap DDP module for direct attribute access
    raw = model.module if hasattr(model, 'module') else model
    motion_ae       = raw.motion_autoencoder    # Frozen
    audio_encoder   = raw.audio_encoder         # Projection trainable, Wav2Vec2 frozen
    emotion_encoder = raw.emotion_encoder       # Frozen
    fmt             = raw.fmt                   # Trainable

    num_prev_frames = int(opt.num_prev_frames)  # L' = 10

    # ==================================================================
    # Step 1: Unpack batch tensors
    # ==================================================================
    # [PRECOMPUTED] source/driving/prev_frames images are no longer passed through
    # the motion autoencoder in training_step; their precomputed latents are loaded
    # from the batch in Step 2.  They are still in the batch for log_val_images.
    # source      = batch['source'].to(device)      # kept in batch for log_val_images decode
    # driving     = batch['driving'].to(device)     # kept in batch for log_val_images display
    # prev_frames = batch['prev_frames'].to(device) # zeros placeholder — not used
    clip_audio  = batch['clip_audio'].to(device)    # Shape: (B, clip_samples) — ~32000
    prev_audio  = batch['prev_audio'].to(device)    # Shape: (B, prev_samples) — ~6400
    has_prev    = batch['has_prev']                  # Shape: (B,) — bool tensor

    B = clip_audio.shape[0]                         # Batch size

    # Create mask for zeroing out samples without previous context
    # has_prev is (B,) bool → float (B, 1, 1) for broadcasting
    has_prev_mask = has_prev.float().to(device).view(B, 1, 1)
    # has_prev_mask Shape: (B, 1, 1) — 1.0 if has prev, 0.0 if not

    # ==================================================================
    # Step 2: Ground-truth motion latents x_1 (Eq. 8) — from precomputed .npy
    #
    # [PRECOMPUTED] latents are loaded from the batch dict, precomputed by
    # step_4_float_only_precompute_motion_latents.py, which runs:
    #   image → EncoderApp → FC → Direction (QR) → x_1
    #
    # ── was: on-the-fly GPU encoding (kept for reference) ────────────────────────────
    # with torch.no_grad():
    #     x_1    = encode_motion_latents(motion_ae, driving, device)
    #     # x_1 Shape: (B, L, dim_w) = (B, 50, 512) — target motion latents
    #     prev_x = encode_motion_latents(motion_ae, prev_frames, device)
    #     # prev_x Shape: (B, L', dim_w) = (B, 10, 512)
    #     prev_x = prev_x * has_prev_mask
    #     # prev_x Shape: (B, L', 512) — zeroed where no prev context
    #     wr, _, _ = encode_reference(motion_ae, source, device)
    #     # wr Shape: (B, dim_w) = (B, 512) — reference motion latent
    # ───────────────────────────────────────────────────────────────────────────────
    x_1    = batch['driving_latents'].to(device)    # (B, L, dim_w) = (B, 50, 512)
    prev_x = batch['prev_latents'].to(device)       # (B, L', dim_w) = (B, 10, 512)
    prev_x = prev_x * has_prev_mask                 # zero out where no prev context
    wr     = batch['source_latent'].to(device)      # (B, dim_w) = (B, 512)
    # ==================================================================
    # Step 3: Encode audio condition w_a and emotion condition w_e
    #
    # Audio path: raw waveform → Wav2Vec2 (frozen) → audio_projection (trainable)
    # The AudioEncoder.forward() handles prev_a + clip_a concatenation,
    # Wav2Vec2 feature extraction, linear interpolation to frame count,
    # and projection to dim_a.
    #
    # Emotion path: raw waveform → Wav2Vec2ForSpeechClassification (frozen)
    # Produces 7-class probability: [angry, disgust, fear, happy, neutral, sad, surprise]
    # ==================================================================

    # Audio encoding: projection is trainable, gradients flow through audio_projection
    # but NOT through frozen Wav2Vec2 backbone
    wa_full = audio_encoder(clip_audio, prev_a=prev_audio)
    # wa_full Shape: (B, L+L', dim_a) = (B, 60, 512)
    # Contains audio features for [prev_frames || current_frames]

    # Split into previous and current audio features
    prev_wa = wa_full[:, :num_prev_frames, :]       # Shape: (B, L', dim_a) = (B, 10, 512)
    wa      = wa_full[:, num_prev_frames:, :]        # Shape: (B, L, dim_a) = (B, 50, 512)

    # Zero out prev_wa for first-chunk samples (no previous context)
    prev_wa = prev_wa * has_prev_mask
    # prev_wa Shape: (B, L', 512)

    # Emotion encoding (frozen): 7-class distribution from speech
    with torch.no_grad():
        we = emotion_encoder.predict_emotion(clip_audio)
        # we Shape: (B, dim_e) = (B, 7) — emotion probabilities
        we = we.unsqueeze(1)
        # we Shape: (B, 1, dim_e) = (B, 1, 7) — unsqueezed for FMT input

    # ==================================================================
    # Step 4: Flow Matching — Sample timestep t and construct OT path
    #
    # Implements Optimal Transport Conditional Flow Matching (Sec 3.1):
    #   - Prior:  p_0 = N(0, I)
    #   - Path:   x_t = (1 - t) * x_0 + t * x_1          (Eq. 5)
    #   - Target: u_t = x_1 - x_0                         (Eq. 5)
    #
    # The OT path is a straight-line interpolation between noise (t=0)
    # and data (t=1), with constant velocity u_t = x_1 - x_0.
    # ==================================================================

    # Sample flow timestep uniformly: t ~ U(0, 1), one per batch element
    t = torch.rand(B, device=device)
    # t Shape: (B,) — scalar timestep per sample

    # Sample from Gaussian prior: x_0 ~ N(0, I)
    x_0 = torch.randn_like(x_1)
    # x_0 Shape: (B, L, dim_w) = (B, 50, 512) — noise

    # Expand t for broadcasting: (B,) → (B, 1, 1) to broadcast over (L, dim_w)
    t_expand = t[:, None, None]
    # t_expand Shape: (B, 1, 1)

    # Construct Optimal Transport interpolation path (Eq. 5):
    #   x_t = (1 - t) * x_0 + t * x_1
    # At t=0: x_t = x_0 (pure noise / prior)
    # At t=1: x_t = x_1 (data / ground truth)
    x_t = (1.0 - t_expand) * x_0 + t_expand * x_1
    # x_t Shape: (B, L, dim_w) = (B, 50, 512) — noisy motion latent at time t

    # Target velocity field (Eq. 5): constant OT velocity
    #   u_t = x_1 - x_0  (does not depend on t)
    v_target = x_1 - x_0
    # v_target Shape: (B, L, dim_w) = (B, 50, 512) — ground truth velocity

    # ==================================================================
    # Step 5: Forward pass through FlowMatchingTransformer (Sec 3.2)
    #
    # The FMT predicts the velocity field v_theta conditioned on:
    #   t:      flow timestep (embedded via sinusoidal + MLP)
    #   x_t:    noisy motion latent (input to denoise)
    #   w_a:    frame-wise audio features
    #   w_r:    identity reference motion
    #   w_e:    emotion distribution
    #   prev_x, prev_wa: autoregressive context from previous chunk
    #
    # CFG training (Sec 3.4): FMT.sequence_embedder() internally applies
    # conditioning dropout — randomly zeroing w_a, w_r, w_e per sample
    # with probabilities audio_dropout_prob, ref_dropout_prob, emotion_dropout_prob.
    # This enables classifier-free guidance at inference time.
    #
    # Frame-wise conditioning (Sec 3.2): conditions are applied per-frame
    # via adaptive LayerNorm (adaLN) in each FMTBlock, enabling temporally
    # varying audio/emotion influence on each generated motion frame.
    # ==================================================================

    # CRITICAL: Clone prev_x before passing to FMT because sequence_embedder()
    # applies in-place dropout (prev_x[dropped_ids] = 0). Without cloning,
    # the loss targets L_OT_context and L_vel would use corrupted values.
    prev_x_target = prev_x.clone()  # Shape: (B, L', 512) — clean target for losses

    use_amp = scaler is not None
    with torch.cuda.amp.autocast(enabled=use_amp):
        v_pred = fmt(
            t,                      # Shape: (B,) — flow timestep
            x_t,                    # Shape: (B, L, 512) — noisy motion latent
            wa,                     # Shape: (B, L, 512) — audio condition w_a
            wr,                     # Shape: (B, 512) — reference condition w_r
            we,                     # Shape: (B, 1, 7) — emotion condition w_e
            prev_x  = prev_x,      # Shape: (B, L', 512) — prev motion (will be modified in-place)
            prev_wa = prev_wa,      # Shape: (B, L', 512) — prev audio context
            train   = True          # Enable CFG conditioning dropout (Sec 4.2)
        )
        # v_pred Shape: (B, L+L', dim_w) = (B, 60, 512)
        # FMT internally concatenates [prev_x, x_t] along time (dim=1),
        # processes all L+L' frames together through transformer blocks,
        # and outputs velocity predictions for all frames.

        # Split predicted velocity into context and current portions
        v_pred_context = v_pred[:, :num_prev_frames, :]
        # v_pred_context Shape: (B, L', dim_w) = (B, 10, 512)
        v_pred_current = v_pred[:, num_prev_frames:, :]
        # v_pred_current Shape: (B, L, dim_w) = (B, 50, 512)

        # ==============================================================
        # Step 6: Compute Losses
        #
        # All norms use L1 distance (Sec 5.2):
        #   "We use L_1 distance for the norm ||·|| in the training objective."
        #
        # Total loss = λ_OT * L_OT + λ_vel * L_vel           (Eq. 13)
        # ==============================================================

        # Loss 1: OT Flow Matching Loss (Eq. 11)
        # L_OT = ||v_t^{1:L} - u_t|| + ||v_t^{-L':0} - w_{r->D}^{-L':0}||
        #
        # Term 1: Current frames — predicted velocity vs target OT velocity
        # u_t = x_1 - x_0 (constant velocity along straight OT path)
        L_OT_current = F.l1_loss(v_pred_current, v_target)
        # L_OT_current Shape: scalar — mean L1 over (B, L, dim_w)

        # Term 2: Context frames — predicted velocity vs clean prev latents
        # The context frames w_{r->D}^{-L':0} are passed clean (not noised),
        # so the model's velocity prediction should reconstruct them.
        # Uses prev_x_target (cloned BEFORE fmt() call) to avoid in-place
        # dropout corruption from sequence_embedder().
        L_OT_context = F.l1_loss(v_pred_context, prev_x_target)
        # L_OT_context Shape: scalar — mean L1 over (B, L', dim_w)

        L_OT = L_OT_current + L_OT_context
        # L_OT Shape: scalar

        # Loss 2: Velocity Consistency Loss (Eq. 12, from Ref [75] MDM)
        # L_vel = ||Δv_t - Δu_t||
        # where Δ = one-frame temporal difference along the frame axis.
        #
        # This loss supervises temporal consistency by ensuring frame-to-frame
        # changes in predicted velocity match those in the target velocity.
        # Applied to the FULL (L'+L) sequence for smooth context→current transition.
        #
        # Construct full target: [w_{r->D}^{-L':0} | u_t] ∈ R^{(L'+L) × d}
        # Uses prev_x_target (clean clone) to avoid in-place dropout corruption.
        full_target = torch.cat([prev_x_target, v_target], dim=1)
        # full_target Shape: (B, L'+L, dim_w) = (B, 60, 512)

        # One-frame temporal difference: Δ[l] = seq[l] - seq[l-1]
        delta_v_pred = v_pred[:, 1:, :] - v_pred[:, :-1, :]
        # delta_v_pred Shape: (B, L'+L-1, dim_w) = (B, 59, 512)
        delta_u_target = full_target[:, 1:, :] - full_target[:, :-1, :]
        # delta_u_target Shape: (B, L'+L-1, dim_w) = (B, 59, 512)

        L_vel = F.l1_loss(delta_v_pred, delta_u_target)
        # L_vel Shape: scalar — mean L1 over (B, L'+L-1, dim_w)

        # Total Loss (Eq. 13):
        # L_total = λ_OT * L_OT + λ_vel * L_vel
        # Paper sets λ_OT = λ_vel = 1 (Sec 5.2)
        loss = opt.lambda_ot * L_OT + opt.lambda_vel * L_vel
        # loss Shape: scalar

    # Collect metrics for logging
    metrics = {
        'loss':         loss.item(),
        'L_OT':         L_OT.item(),
        'L_OT_current': L_OT_current.item(),
        'L_OT_context': L_OT_context.item(),
        'L_vel':        L_vel.item(),
    }

    return loss, metrics


@torch.no_grad()
def compute_val_image_metrics(pred_frames_list, gt_frames_list, pred_latents, gt_latents, device):
    """
    Compute per-frame image quality metrics between predicted and ground-truth decoded frames.

    Metrics computed (paper Table 1 / Sec 5.3 — lightweight proxies computable during training):
        - PSNR  ↑ : Peak Signal-to-Noise Ratio  (higher = better pixel fidelity)
        - SSIM  ↑ : Structural Similarity Index  (higher = better structure preservation)
        - LPIPS ↓ : Learned Perceptual Similarity (lower = more perceptually similar; uses VGG)
        - Latent_L2 ↓ : L2 distance of FLOAT motion latents (proxy for motion accuracy)

    Note: FID, FVD, CSIM, E-FID, P-FID, LSE-D, LSE-C (the full paper Table 1 metrics)
    require large evaluation sets and offline tools (Inception, ArcFace, SyncNet).
    These lightweight metrics serve as fast training-time proxies logged every display_freq steps.
    They measure FLOAT's learned velocity field quality — specifically how well the predicted
    motion latents x_1_pred (from 10-step ODE) match the ground-truth latents x_1.

    Args:
        pred_frames_list: list of (B, 3, H, W) tensors in [-1, 1], one per vis frame
        gt_frames_list:   list of (B, 3, H, W) tensors in [-1, 1], one per vis frame
        pred_latents:     (B, L, dim_w) — predicted motion latents from ODE (FMT output)
        gt_latents:       (B, L, dim_w) — ground-truth motion latents
        device:           CUDA device

    Returns:
        dict with scalar float values: psnr, ssim, lpips (optional), latent_l2
    """
    # Try to import LPIPS; fall back gracefully if not installed
    try:
        import lpips as lpips_lib
        if not hasattr(compute_val_image_metrics, '_lpips_fn'):
            compute_val_image_metrics._lpips_fn = lpips_lib.LPIPS(net='vgg').to(device).eval()
        lpips_fn = compute_val_image_metrics._lpips_fn
        has_lpips = True
    except ImportError:
        has_lpips = False

    psnr_vals  = []
    ssim_vals  = []
    lpips_vals = []

    for pred_f, gt_f in zip(pred_frames_list, gt_frames_list):
        # Normalize from [-1, 1] → [0, 1]
        pred_01 = (pred_f.clamp(-1, 1) + 1) / 2   # (B, 3, H, W)
        gt_01   = (gt_f.clamp(-1, 1)   + 1) / 2   # (B, 3, H, W)

        # PSNR per sample, then average over batch
        mse = F.mse_loss(pred_01, gt_01, reduction='none').mean(dim=[1, 2, 3])  # (B,)
        psnr_per = 10 * torch.log10(1.0 / (mse + 1e-8))                         # (B,)
        psnr_vals.append(psnr_per.mean().item())

        # SSIM — inline implementation (avoids torchmetrics dependency)
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        mu_p = F.avg_pool2d(pred_01, 11, stride=1, padding=5)
        mu_g = F.avg_pool2d(gt_01,   11, stride=1, padding=5)
        mu_p2 = mu_p ** 2
        mu_g2 = mu_g ** 2
        mu_pg = mu_p * mu_g
        sigma_p2 = F.avg_pool2d(pred_01 ** 2, 11, stride=1, padding=5) - mu_p2
        sigma_g2 = F.avg_pool2d(gt_01   ** 2, 11, stride=1, padding=5) - mu_g2
        sigma_pg = F.avg_pool2d(pred_01 * gt_01, 11, stride=1, padding=5) - mu_pg
        ssim_map = ((2 * mu_pg + C1) * (2 * sigma_pg + C2)) / \
                   ((mu_p2 + mu_g2 + C1) * (sigma_p2 + sigma_g2 + C2))
        ssim_vals.append(ssim_map.mean().item())

        # LPIPS (optional — install: pip install lpips)
        if has_lpips:
            lp = lpips_fn(pred_f.to(device), gt_f.to(device))  # (B, 1, 1, 1)
            lpips_vals.append(lp.mean().item())

    # Latent L2: RMSE between predicted and GT motion latents (direct FMT quality measure)
    latent_l2 = F.mse_loss(pred_latents.float(), gt_latents.float()).sqrt().item()

    result = {
        'psnr':      float(sum(psnr_vals)  / len(psnr_vals)),
        'ssim':      float(sum(ssim_vals)  / len(ssim_vals)),
        'latent_l2': latent_l2,
    }
    if has_lpips:
        result['lpips'] = float(sum(lpips_vals) / len(lpips_vals))

    return result


# ─────────────────────────────────────────────────────────────────────────────
# CSIM — ArcFace Cosine Identity Similarity
# ─────────────────────────────────────────────────────────────────────────────

def _load_arcface(ckpt_path, device):
    """
    Load ArcFace model. Tries insightface ONNX (auto-downloads buffalo_l), then
    falls back to a .pth ResNet-50 checkpoint.
    Returns (model_fn, has_model). model_fn(imgs_tensor) -> (N, 512) L2-normed embeddings.
    """
    # Option 1: insightface ONNX (pip install insightface onnxruntime-gpu)
    try:
        import insightface
        from insightface.app import FaceAnalysis
        if not hasattr(_load_arcface, '_app'):
            root = ckpt_path if (ckpt_path and os.path.isdir(ckpt_path)) else os.path.expanduser('~/.insightface')
            _load_arcface._app = FaceAnalysis(name='buffalo_l', root=root,
                                               providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            _load_arcface._app.prepare(ctx_id=0, det_size=(112, 112))
        app = _load_arcface._app

        def _insightface_fn(imgs_tensor):
            imgs_np = ((imgs_tensor.clamp(-1,1)+1)/2*255).byte().permute(0,2,3,1).cpu().numpy()
            embeds = []
            for img in imgs_np:
                faces = app.get(img[..., ::-1])  # RGB→BGR for insightface
                if faces:
                    embeds.append(torch.tensor(faces[0].normed_embedding))
                else:
                    embeds.append(torch.zeros(512))
            return torch.stack(embeds).to(imgs_tensor.device)
        return _insightface_fn, True
    except Exception:
        pass

    # Option 2: plain .pth checkpoint (w600k_r50 or similar)
    if ckpt_path and os.path.exists(ckpt_path) and ckpt_path.endswith('.pth'):
        try:
            from torchvision.models import resnet50
            if not hasattr(_load_arcface, '_pth_model'):
                m = resnet50(num_classes=512)
                sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                if isinstance(sd, dict):
                    sd = sd.get('state_dict', sd.get('backbone', sd))
                m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=False)
                m = m.to(device).eval()
                _load_arcface._pth_model = m

            def _pth_fn(imgs_tensor):
                imgs = F.interpolate(imgs_tensor.clamp(-1,1), size=(112,112),
                                     mode='bilinear', align_corners=False)
                with torch.no_grad():
                    emb = _load_arcface._pth_model(imgs.to(device))
                return F.normalize(emb, dim=-1)
            return _pth_fn, True
        except Exception:
            pass

    return None, False


@torch.no_grad()
def compute_csim(source_frames, pred_frames_list, arcface_fn):
    """
    CSIM: Mean ArcFace cosine similarity between source identity embedding
    and each predicted frame's embedding.

    Measures identity preservation — does the generated face still look like
    the source person across different poses and expressions?

    source_frames:    (B, 3, H, W) in [-1,1] — identity reference images
    pred_frames_list: list of (B, 3, H, W)  — FMT-predicted decoded frames
    arcface_fn:       callable from _load_arcface
    Returns: float CSIM value (higher = better identity preservation)
    """
    src_emb = F.normalize(arcface_fn(source_frames).float(), dim=-1)  # (B, 512)
    sims = []
    for pred_f in pred_frames_list:
        gen_emb = F.normalize(arcface_fn(pred_f).float(), dim=-1)
        sims.append((src_emb * gen_emb).sum(dim=-1).mean().item())
    return float(sum(sims) / len(sims))


# ─────────────────────────────────────────────────────────────────────────────
# LSE-D / LSE-C — SyncNet Lip-Sync Error
# ─────────────────────────────────────────────────────────────────────────────

def _load_syncnet(ckpt_path, device):
    """
    Load SyncNet for LSE computation. Compatible with Wav2Lip's SyncNet_color.
    Returns (model, has_model: bool).
    """
    if not ckpt_path or not os.path.exists(ckpt_path):
        return None, False
    try:
        # Try importing from the same directory as the checkpoint
        import sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(ckpt_path)))
        try:
            from syncnet_models import SyncNet_color as _SN
        except ImportError:
            # Minimal inline SyncNet architecture (Wav2Lip compatible)
            class _SN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.face_encoder = nn.Sequential(
                        nn.Conv3d(3, 32, (7,7,7), (1,1,2), (0,3,3)), nn.BatchNorm3d(32), nn.ReLU(),
                        nn.Conv3d(32, 64, (3,3,3), (1,2,2), (1,1,1)), nn.BatchNorm3d(64), nn.ReLU(),
                        nn.Conv3d(64, 64, (3,3,3), (1,1,1), (1,1,1)), nn.BatchNorm3d(64), nn.ReLU(),
                        nn.Conv3d(64,128, (3,3,3), (1,2,2), (1,1,1)), nn.BatchNorm3d(128), nn.ReLU(),
                        nn.Conv3d(128,256,(3,3,3), (1,2,2), (1,1,1)), nn.BatchNorm3d(256), nn.ReLU(),
                        nn.Conv3d(256,512,(3,3,3), (1,2,2), (1,1,1)), nn.BatchNorm3d(512), nn.ReLU(),
                    )
                    self.audio_encoder = nn.Sequential(
                        nn.Conv2d(1, 32, (3,3), (1,2), (1,1)), nn.BatchNorm2d(32), nn.ReLU(),
                        nn.Conv2d(32, 64, (3,3), (1,2), (1,1)), nn.BatchNorm2d(64), nn.ReLU(),
                        nn.Conv2d(64, 64, (3,3), (1,1), (1,1)), nn.BatchNorm2d(64), nn.ReLU(),
                        nn.Conv2d(64,128, (3,3), (2,2), (1,1)), nn.BatchNorm2d(128), nn.ReLU(),
                        nn.Conv2d(128,128,(3,3), (1,1), (1,1)), nn.BatchNorm2d(128), nn.ReLU(),
                        nn.Conv2d(128,256,(3,3), (2,2), (1,1)), nn.BatchNorm2d(256), nn.ReLU(),
                        nn.Conv2d(256,512,(3,3), (2,2), (1,1)), nn.BatchNorm2d(512), nn.ReLU(),
                    )
                def forward_face(self, x):  return self.face_encoder(x).flatten(1)
                def forward_audio(self, x): return self.audio_encoder(x).flatten(1)

        if not hasattr(_load_syncnet, '_model'):
            sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if isinstance(sd, dict) and 'state_dict' in sd:
                sd = sd['state_dict']
            m = _SN()
            m.load_state_dict({k.replace('module.',''): v for k, v in sd.items()}, strict=False)
            m = m.to(device).eval()
            _load_syncnet._model = m
        return _load_syncnet._model, True
    except Exception as e:
        print(f"  [LSE] SyncNet load failed: {e}")
        return None, False


@torch.no_grad()
def compute_lse(pred_frames_list, clip_audio_waveform, device, syncnet_model,
               fps=25.0, sr=16000):
    """
    LSE-D / LSE-C: SyncNet lip-sync error distance and confidence.

    Slides a 5-frame window over predicted frames and corresponding mel
    audio, passing each pair through SyncNet's face + audio encoders.
    LSE-D = mean feature distance (lower = better sync)
    LSE-C = mean cosine similarity as confidence (higher = better sync)

    pred_frames_list:     list of (B,3,H,W) in [-1,1] — predicted frames in temporal order
    clip_audio_waveform:  (B, T_audio) — raw 16kHz waveform for the clip
    Returns: dict {'lse_d': float, 'lse_c': float} or {} if failed
    """
    B = clip_audio_waveform.shape[0]
    # Wav2Lip SyncNet mel alignment: hop=200 → mel_rate=80Hz / fps=25 → 3.2 mel cols per frame
    # 5-frame window = 16 mel cols total  (Wav2Lip syncnet_mel_step_size = 16)
    hop_length    = 200
    mel_step_size = 16                        # total mel columns for 5-frame window
    mel_idx_mult  = (sr / hop_length) / fps  # mel frames per video frame = 80/25 = 3.2

    lse_d_all, lse_c_all = [], []
    for b in range(B):
        # Build mouth-region crops (bottom half of 96×96 resize)
        mouths = []
        for ft in pred_frames_list:
            fr = ((ft[b].clamp(-1,1)+1)/2*255).byte().permute(1,2,0).cpu().numpy()
            fr = cv2.resize(fr, (96, 96))
            mouths.append(fr[48:, :, :])   # (48, 96, 3) mouth region

        if len(mouths) < 5:
            continue

        # Mel spectrogram (hop=200 matches Wav2Lip SyncNet training)
        wav = clip_audio_waveform[b].cpu().numpy().astype(np.float32)
        mel = librosa.feature.melspectrogram(y=wav, sr=int(sr), n_fft=800,
                                              hop_length=hop_length, win_length=800,
                                              n_mels=80, fmin=55, fmax=7600)
        mel = np.log(mel + 1e-6)  # log-mel

        frame_d, frame_c = [], []
        for i in range(len(mouths) - 5 + 1):
            # Face chunk: (1, 3, 5, 48, 96)
            fc = np.stack(mouths[i:i+5], axis=0).transpose(3,0,1,2)  # (3,5,48,96)
            face_t = torch.from_numpy(fc.astype(np.float32)/127.5-1.0).unsqueeze(0).to(device)

            # Audio chunk: (1, 1, 80, mel_step_size)
            ms = int(i * mel_idx_mult)
            me = ms + mel_step_size
            if me > mel.shape[1]:
                break
            audio_t = torch.from_numpy(mel[:, ms:me]).unsqueeze(0).unsqueeze(0).to(device)

            fe = F.normalize(syncnet_model.forward_face(face_t).float(),  dim=-1)
            ae = F.normalize(syncnet_model.forward_audio(audio_t).float(), dim=-1)
            frame_d.append(F.pairwise_distance(fe, ae).item())
            frame_c.append((fe * ae).sum(dim=-1).item())

        if frame_d:
            lse_d_all.append(float(np.mean(frame_d)))
            lse_c_all.append(float(np.mean(frame_c)))

    if not lse_d_all:
        return {}
    return {'lse_d': float(np.mean(lse_d_all)), 'lse_c': float(np.mean(lse_c_all))}


# ─────────────────────────────────────────────────────────────────────────────
# FID — Full Test-Set Fréchet Inception Distance at a single checkpoint
# ─────────────────────────────────────────────────────────────────────────────
# WHY NOT ACCUMULATE ACROSS STEPS:
#   Accumulating features across val calls at steps 5000, 10000, ... mixes
#   Inception features from DIFFERENT model checkpoints (bad early model mixed
#   with better later model). The resulting FID is a meaningless average over
#   training time — not the quality of any single model.
#
# CORRECT APPROACH:
#   At a specific step, run the CURRENT model over the ENTIRE test set,
#   collect all Inception features from real and generated frames at that
#   one checkpoint, then compute FID. This gives a statistically valid
#   estimate of the current model's frame quality distribution.

def _get_inception(device):
    """Load InceptionV3 (pretrained) with the classifier replaced by Identity → 2048-d pool features."""
    if not hasattr(_get_inception, '_model'):
        from torchvision.models import inception_v3, Inception_V3_Weights
        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        m.aux_logits = False
        m = m.to(device).eval()
        _get_inception._model = m
    return _get_inception._model


@torch.no_grad()
def _inception_feats(frames_list, device):
    """frames_list: list of (B, 3, H, W) in [-1,1] → (N, 2048) CPU tensor."""
    model = _get_inception(device)
    _IN_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    _IN_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    for f in frames_list:
        imgs = (F.interpolate(f.clamp(-1,1), size=(299,299), mode='bilinear', align_corners=False) + 1) / 2
        imgs = (imgs.to(device) - _IN_MEAN) / _IN_STD
        feats.append(model(imgs).cpu())
    return torch.cat(feats, dim=0)


def _frechet_distance(mu1, sig1, mu2, sig2):
    """Fréchet distance between two Gaussians: ||mu1-mu2||^2 + Tr(s1+s2-2*sqrt(s1@s2))."""
    from scipy.linalg import sqrtm
    diff = mu1 - mu2
    cm, _ = sqrtm(sig1 @ sig2, disp=False)
    if np.iscomplexobj(cm):
        cm = cm.real
    return float(np.dot(diff, diff) + np.trace(sig1 + sig2 - 2 * cm))


@torch.no_grad()
def compute_fid_on_test_set(model, test_loader, opt, device, global_step, n_vis_frames=4):
    """
    Compute FID by running the CURRENT model over the ENTIRE test set.

    All real and generated frames come from the SAME model checkpoint at
    global_step — no mixing across training history.

    How it works:
        For each test batch:
          1. Run 10-step ODE to get x_1_pred (predicted motion latents)
          2. Decode x_1_pred and x_1 (GT latents) → n_vis_frames pairs of frames per clip
          3. Pass each through InceptionV3 → 2048-d features
        Collect all real_feats (N, 2048) and gen_feats (N, 2048).
        Fit a Gaussian to each and compute Fréchet distance.

    Args:
        model:         FLOAT model (DDP-wrapped or raw)
        test_loader:   DataLoader over the full test set (not an iterator)
        opt:           Training options
        device:        CUDA device
        global_step:   Current step (for logging only)
        n_vis_frames:  Number of frames per clip to decode for FID

    Returns:
        float FID score, or raises if N < 2048 (unreliable estimate)
    """
    raw = model.module if hasattr(model, 'module') else model
    motion_ae       = raw.motion_autoencoder
    audio_encoder   = raw.audio_encoder
    emotion_encoder = raw.emotion_encoder
    fmt             = raw.fmt
    num_prev_frames = int(opt.num_prev_frames)

    real_feats_list = []
    gen_feats_list  = []

    for batch in tqdm(test_loader, desc=f'  [FID S{global_step:07d}] Running test set', leave=False):
        source   = batch['source'].to(device)
        driving  = batch['driving'].to(device)
        x_1      = batch['driving_latents'].to(device)
        prev_x   = batch['prev_latents'].to(device)
        wr       = batch['source_latent'].to(device)
        has_prev = batch['has_prev'].float().to(device).view(source.shape[0], 1, 1)
        prev_x   = prev_x * has_prev

        clip_audio = batch['clip_audio'].to(device)
        prev_audio = batch['prev_audio'].to(device)
        wa_full    = audio_encoder(clip_audio, prev_a=prev_audio)
        prev_wa    = wa_full[:, :num_prev_frames, :] * has_prev
        wa         = wa_full[:, num_prev_frames:, :]
        we         = emotion_encoder.predict_emotion(clip_audio).unsqueeze(1)

        # Source appearance for decoding
        s_r, _, s_r_feats = motion_ae.enc(source, input_target=None)

        # 10-step Euler ODE
        B = source.shape[0]
        x_curr = torch.randn_like(x_1)
        dt = 1.0 / 10
        for i in range(10):
            t_tensor = torch.full((B,), i * dt, device=device)
            v_pred = fmt(t_tensor, x_curr, wa, wr, we,
                         prev_x=prev_x, prev_wa=prev_wa, train=False)
            x_curr = x_curr + v_pred[:, num_prev_frames:, :] * dt
        x_1_pred = x_curr

        # Decode n_vis frames from GT and predicted latents
        n_vis = min(n_vis_frames, x_1.shape[1])
        gt_frames   = []
        pred_frames = []
        for i in range(n_vis):
            img_gt,   _ = motion_ae.dec(s_r + x_1[:, i],      alpha=None, feats=s_r_feats)
            img_pred, _ = motion_ae.dec(s_r + x_1_pred[:, i], alpha=None, feats=s_r_feats)
            gt_frames.append(img_gt)
            pred_frames.append(img_pred)

        real_feats_list.append(_inception_feats(gt_frames,   device))
        gen_feats_list.append( _inception_feats(pred_frames, device))

    real_all = torch.cat(real_feats_list, dim=0)   # (N_total, 2048)
    gen_all  = torch.cat(gen_feats_list,  dim=0)

    N = real_all.shape[0]
    tqdm.write(f"  [FID S{global_step:07d}] Computing FID from {N} frame pairs over full test set")
    if N < 2048:
        import warnings
        warnings.warn(
            f"FID skipped: only {N} frames collected from the test set (need ≥2048 for a "
            f"statistically reliable estimate). Increase test-set size or set "
            f"--fid_accum_freq 0 to disable FID.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    mu_r  = real_all.mean(0).numpy()
    sig_r = np.cov(real_all.T.numpy(), rowvar=True)
    mu_g  = gen_all.mean(0).numpy()
    sig_g = np.cov(gen_all.T.numpy(),  rowvar=True)
    return _frechet_distance(mu_r, sig_r, mu_g, sig_g)



@torch.no_grad()
def log_val_images(model, batch, opt, device, global_step, n_vis_frames=6,
                   arcface_fn=None, syncnet_model=None):
    """
    Decode motion latents back to images and log to wandb at display_freq.

    Mirrors LIA's image logging at display_freq but adapted for FLOAT:
    the FLOAT model works in latent space, so we decode predicted and
    ground-truth motion latents through the frozen motion autoencoder
    to produce visible reconstruction quality checks.

    Logs 4 sets of frame strips (n_vis_frames frames each) to wandb:
        images/source       — identity reference frame (same for all)
        images/driving_gt   — ground truth driving frames (target)
        images/recon_gt     — GT motion latents decoded → should match driving_gt
        images/recon_pred   — predicted motion latents decoded → FLOAT training progress

    Also computes and logs lightweight paper-proxy metrics over ALL B samples × n_vis frames:
        val/psnr      ↑  PSNR in dB
        val/ssim      ↑  SSIM
        val/lpips     ↓  LPIPS/VGG (if lpips package installed)
        val/latent_l2 ↓  RMSE of FMT predicted vs GT motion latents

    Args:
        model:         FLOAT model (DDP-wrapped or raw)
        batch:         Test batch dict from DataLoader
        opt:           Training options
        device:        CUDA device
        global_step:   Current training step (for wandb x-axis)
        n_vis_frames:  Number of driving frames to visualize (default 4)

    Returns:
        img_metrics: dict with scalar metric values (psnr, ssim, lpips, latent_l2)
    """
    raw = model.module if hasattr(model, 'module') else model
    motion_ae       = raw.motion_autoencoder
    audio_encoder   = raw.audio_encoder
    emotion_encoder = raw.emotion_encoder
    fmt             = raw.fmt

    num_prev_frames = int(opt.num_prev_frames)

    # ---- Unpack batch ----
    source      = batch['source'].to(device)        # (B, 3, H, W) — needed for decode
    driving     = batch['driving'].to(device)       # (B, L, 3, H, W) — for gt_driving_frames display
    # prev_frames = batch['prev_frames'].to(device) # [PRECOMPUTED] zeros placeholder — not encoded
    clip_audio  = batch['clip_audio'].to(device)    # (B, clip_samples)
    prev_audio  = batch['prev_audio'].to(device)    # (B, prev_samples)
    has_prev    = batch['has_prev']

    B = source.shape[0]
    has_prev_mask = has_prev.float().to(device).view(B, 1, 1)

    # ---- Encode source appearance + skip features (for image decoding) ----
    # s_r is the appearance style code; s_r_feats are skip-connection feature maps.
    # These are different from the motion latent wr — the decoder uses:
    #   img = dec(s_r + w_d, alpha=None, feats=s_r_feats)
    # where w_d is a motion latent offset in dim_w space.
    s_r, _, s_r_feats = motion_ae.enc(source, input_target=None)
    # s_r Shape: (B, 512)

    # ---- Load precomputed motion latents from batch ----
    # [PRECOMPUTED] — was: on-the-fly GPU encoding
    # x_1    = encode_motion_latents(motion_ae, driving, device)      # (B, L, 512)
    # prev_x = encode_motion_latents(motion_ae, prev_frames, device)  # (B, L', 512)
    # prev_x = prev_x * has_prev_mask
    # wr, _, _ = encode_reference(motion_ae, source, device)          # (B, 512)
    x_1    = batch['driving_latents'].to(device)    # (B, L, 512)
    prev_x = batch['prev_latents'].to(device)       # (B, L', 512)
    prev_x = prev_x * has_prev_mask
    wr     = batch['source_latent'].to(device)      # (B, 512)

    # Reference motion latent wr (for FMT conditioning) — now loaded from batch above

    # ---- Audio + emotion conditioning ----
    wa_full = audio_encoder(clip_audio, prev_a=prev_audio)          # (B, L+L', 512)
    prev_wa = wa_full[:, :num_prev_frames, :] * has_prev_mask       # (B, L', 512)
    wa      = wa_full[:, num_prev_frames:, :]                       # (B, L, 512)
    we      = emotion_encoder.predict_emotion(clip_audio).unsqueeze(1)  # (B, 1, 7)

    # ---- 10-step Euler integration: ODE solver from t=0 to t=1 ----
    # Replaces the single-step prediction to match actual multi-step inference quality.
    nfe = 10
    dt = 1.0 / nfe
    x_curr = torch.randn_like(x_1)  # Start from pure noise at t=0
    
    for i in range(nfe):
        t_val = i * dt
        t_tensor = torch.full((B,), t_val, device=device)
        
        v_pred_step = fmt(
            t_tensor, x_curr, wa, wr, we,
            prev_x  = prev_x,
            prev_wa = prev_wa,
            train   = False,
        )
        v_pred_current_step = v_pred_step[:, num_prev_frames:, :]
        
        x_curr = x_curr + v_pred_current_step * dt
        
    x_1_pred = x_curr  # Final integrated latent at t=1

    # ---- Decode motion latents → frames ----
    # Decoder (Eq. 8): img = dec(s_r + w_d, alpha=None, feats=s_r_feats)
    # s_r is appearance; w_d is motion offset in latent space.
    n_vis = min(n_vis_frames, x_1.shape[1])
    gt_driving_frames = []   # Raw frames loaded from disk
    gt_recon_frames   = []   # source + GT motion latents → should match GT frames
    pred_recon_frames = []   # source + predicted motion latents → training progress

    for i in range(n_vis):
        gt_driving_frames.append(driving[:, i])                     # (B, 3, H, W)

        img_gt, _   = motion_ae.dec(s_r + x_1[:, i],      alpha=None, feats=s_r_feats)
        img_pred, _ = motion_ae.dec(s_r + x_1_pred[:, i], alpha=None, feats=s_r_feats)
        gt_recon_frames.append(img_gt)                              # (B, 3, H, W)
        pred_recon_frames.append(img_pred)                          # (B, 3, H, W)

    # ---- Compute image quality metrics on ALL B samples × n_vis frames ----
    # These measure the quality of FLOAT's FMT predictions specifically:
    #   pred_recon = decoded from x_1_pred (FMT 10-step ODE output)
    #   gt_recon   = decoded from x_1 (ground-truth motion latents)
    # So PSNR/SSIM/LPIPS reflect FMT prediction quality, NOT motion AE reconstruction quality.
    # Latent L2 is a direct measure of ODE quality in latent space.
    img_metrics = compute_val_image_metrics(
        pred_frames_list=pred_recon_frames,
        gt_frames_list=gt_recon_frames,
        pred_latents=x_1_pred,
        gt_latents=x_1,
        device=device,
    )

    # ---- CSIM (ArcFace identity similarity) ----
    if arcface_fn is not None:
        img_metrics['csim'] = compute_csim(source, pred_recon_frames, arcface_fn)

    # ---- LSE-D / LSE-C (SyncNet lip-sync) ----
    if syncnet_model is not None:
        img_metrics.update(
            compute_lse(pred_recon_frames, batch['clip_audio'].to(device),
                        device, syncnet_model, fps=opt.fps, sr=opt.sampling_rate)
        )

    # ---- Build wandb image grids (first batch item only) ----
    def make_wandb_grid(frames_list):
        """Stack n_vis frames side-by-side as a single wandb.Image (first sample in batch)."""
        imgs = torch.stack([f[0] for f in frames_list], dim=0)     # (n_vis, 3, H, W)
        imgs = (imgs.clamp(-1, 1) + 1) / 2                         # Normalize to [0, 1]
        grid = torchvision.utils.make_grid(imgs, nrow=n_vis, normalize=False, padding=2)
        return wandb.Image(grid)

    src_img = (source[0].clamp(-1, 1) + 1) / 2                     # (3, H, W) in [0, 1]

    metric_log = {
        'images/source':      wandb.Image(src_img),
        'images/driving_gt':  make_wandb_grid(gt_driving_frames),
        'images/recon_gt':    make_wandb_grid(gt_recon_frames),
        'images/recon_pred':  make_wandb_grid(pred_recon_frames),
        'val/psnr':           img_metrics['psnr'],
        'val/ssim':           img_metrics['ssim'],
        'val/latent_l2':      img_metrics['latent_l2'],
        'step':               global_step,
    }
    for key in ('lpips', 'csim', 'lse_d', 'lse_c'):
        if key in img_metrics:
            metric_log[f'val/{key}'] = img_metrics[key]
    wandb.log(metric_log)
    return img_metrics


@torch.no_grad()
def log_val_video(model, fixed_val_clip, opt, device, global_step, nfe=10):
    """
    Generate a video from a fixed val clip and log to wandb at video_freq.

    Uses the FLOAT model's full multi-chunk inference pipeline:
        1. Load full audio from disk → full clip duration, not just 2s
        2. Encode source frame (frame 0 of the clip)
        3. FLOAT.inference(): ODE sample (nfe Euler steps) per 50-frame chunk,
           each chunk decoded via the frozen LIA Generator (motion_autoencoder.dec)
        4. Write MP4, upload to wandb, delete temp file

    Always uses the same fixed clip so videos are directly comparable across
    checkpoints — same source face, same audio, only the model weights change.

    Args:
        fixed_val_clip: (vid_path, audio_path, n_frames) from test_dataset.clips[0]

    Input:
        source:     first frame of vid_path (0000000.png), normalized to [-1, 1]
        full_audio: entire WAV loaded via librosa, Wav2Vec2-normalized

    Output (wandb):
        video/sample: wandb.Video — full-length MP4 @ opt.fps
    """
    vid_path, audio_path, n_frames = fixed_val_clip
    raw = model.module if hasattr(model, 'module') else model

    # ---- Load source frame: first frame of the clip ----
    frame_path = os.path.join(vid_path, '0000000.png')
    img = cv2.imread(frame_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    h, w = img.shape[:2]
    if h != opt.input_size or w != opt.input_size:
        interp = cv2.INTER_AREA if h > opt.input_size else cv2.INTER_CUBIC
        img = cv2.resize(img, (opt.input_size, opt.input_size), interpolation=interp)
    source = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)  # (1, 3, H, W)

    # ---- Load full audio from disk ----
    # Using the entire clip audio so video duration matches the actual clip,
    # not just the 2-second DataLoader window.
    waveform, _ = librosa.load(audio_path, sr=int(opt.sampling_rate))
    # Wav2Vec2-style normalization (zero mean, unit variance)
    mean = waveform.mean()
    var  = waveform.var()
    waveform = (waveform - mean) / (np.sqrt(var) + 1e-7)
    full_audio = torch.from_numpy(waveform.astype(np.float32)).unsqueeze(0).to(device)  # (1, N)

    # ---- Run full inference with fixed noise seed ----
    # FLOAT.sample() draws x0 ~ N(0,I) per ODE chunk via torch.randn.
    # Without a fixed seed, x0 differs every call even though source and audio
    # are identical — producing visually different videos across checkpoints.
    # We save the global RNG state, seed with opt.seed, run inference, then
    # restore — so training's random stream is unaffected.
    #
    # Pipeline: ODE per 50-frame chunk (nfe Euler steps, noise → motion latents)
    #           → decode each frame via motion_autoencoder.dec() (LIA Generator)
    # T = ceil(N_audio_samples * fps / sampling_rate) frames total.
    rng_cpu = torch.get_rng_state()
    rng_gpu = torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None
    torch.manual_seed(opt.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.seed)

    data_out = raw.inference({'s': source, 'a': full_audio}, nfe=nfe)

    torch.set_rng_state(rng_cpu)
    if rng_gpu is not None:
        torch.cuda.set_rng_state(rng_gpu, device)

    # d_hat: (T, 3, H, W) after B=1 squeeze, values in [-1, 1]
    frames = data_out['d_hat']
    if frames.dim() == 3:
        frames = frames.unsqueeze(0)  # safety: T=1 edge case

    # Convert to uint8 THWC for torchvision.io.write_video
    frames_uint8 = ((frames.clamp(-1, 1) + 1) / 2 * 255).byte().cpu()
    frames_uint8 = frames_uint8.permute(0, 2, 3, 1).contiguous()  # (T, H, W, 3)

    tmp_path = os.path.join(
        tempfile.gettempdir(), f'float_val_step{global_step:07d}.mp4'
    )
    torchvision.io.write_video(tmp_path, frames_uint8, fps=float(opt.fps))

    wandb.log({
        'video/sample': wandb.Video(tmp_path, fps=int(opt.fps), format='mp4'),
        'step':         global_step,
    })

    os.remove(tmp_path)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                     INFRASTRUCTURE UTILITIES                        ║
# ╚══════════════════════════════════════════════════════════════════════╝

def setup_distributed():
    """
    Initialize distributed training (DDP) if launched via torchrun.
    Falls back to single-GPU mode if LOCAL_RANK is not set.

    Returns:
        rank:       Global rank (0 for single-GPU)
        local_rank: Local rank for torch.cuda.set_device
        world_size: Number of processes (1 for single-GPU)
        is_ddp:     Whether DDP is active
    """
    if 'LOCAL_RANK' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        rank = int(os.environ.get('RANK', local_rank))
        world_size = int(os.environ.get('WORLD_SIZE', 1))

        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)

        if rank == 0:
            print(f"[DDP] Initialized: rank={rank}, world_size={world_size}")

        return rank, local_rank, world_size, True
    else:
        device_id = 0
        torch.cuda.set_device(device_id)
        print(f"[Single-GPU] Using cuda:{device_id}")
        return 0, 0, 1, False


def load_motion_ae_weights(model, ckpt_path, device):
    """
    Load frozen motion autoencoder weights from a separate checkpoint.

    Supports two checkpoint formats:
        1. Full FLOAT checkpoint (float.pth)
           — Contains motion_autoencoder.*, fmt.*, audio_encoder.* keys
           — Loads all matching params (including motion AE weights)
           — FMT params are overwritten if present (will be re-initialized or resumed)

        2. Standalone motion autoencoder / LIA checkpoint
           — Contains enc.* and dec.* keys directly
           — Loaded into model.motion_autoencoder

    Args:
        model:     FLOAT model (unwrapped, not DDP)
        ckpt_path: Path to .pth checkpoint file
        device:    Target CUDA device
    """
    if not os.path.exists(ckpt_path):
        print(f"  [WARNING] Checkpoint not found: {ckpt_path}")
        print(f"  [WARNING] Motion autoencoder is randomly initialized.")
        return

    print(f"  [Checkpoint] Loading motion AE from: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # Detect format: full FLOAT checkpoint vs standalone autoencoder
    float_keys = [k for k in state_dict.keys() if k.startswith('motion_autoencoder.')]

    if float_keys:
        # Format 1: Full FLOAT checkpoint — load all matching params
        loaded = 0
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in state_dict:
                    param.copy_(state_dict[name])
                    loaded += 1
                elif 'wav2vec2' in name:
                    pass  # Wav2Vec2 loaded from pretrained dir, not from this ckpt
        print(f"  [Checkpoint] Loaded {loaded} params from full FLOAT checkpoint")
    elif 'gen' in state_dict:
        # Format 2: LIA training checkpoint — Generator lives under the 'gen' key
        ae_state = {}
        for k, v in state_dict['gen'].items():
            # Handle 'module.' prefix (from DDP saves)
            clean_k = k[7:] if k.startswith('module.') else k
            ae_state[clean_k] = v

        model.motion_autoencoder.load_state_dict(ae_state, strict=True)
        print("  [Checkpoint] LIA Generator checkpoint loaded (strict=True — all keys matched)")
    else:
        # Format 3: Standalone autoencoder export — flat enc.* / dec.* keys
        ae_state = {}
        for k, v in state_dict.items():
            clean_k = k[7:] if k.startswith('module.') else k
            ae_state[clean_k] = v

        model.motion_autoencoder.load_state_dict(ae_state, strict=True)
        print("  [Checkpoint] Standalone autoencoder loaded (strict=True — all keys matched)")

    del state_dict
    torch.cuda.empty_cache()


def prune_checkpoints(ckpt_dir, prefix, max_keep=10):
    """
    Keep only the `max_keep` most recent checkpoints whose filenames match
    `{prefix}_*.pth` (ignoring `_inference.pth` / `_trainable.pth` variants).
    Deletes the primary `.pth`, `_inference.pth`, and `_trainable.pth` files
    for any checkpoint that falls outside the retention window.
    """
    import glob
    pattern = os.path.join(ckpt_dir, f'{prefix}_*.pth')
    # Collect primary checkpoints only (exclude variant suffixes)
    candidates = [
        p for p in glob.glob(pattern)
        if not p.endswith('_inference.pth') and not p.endswith('_trainable.pth')
    ]
    # Sort oldest-first by filename (numeric suffix sorts correctly zero-padded)
    candidates.sort()
    to_delete = candidates[:-max_keep] if len(candidates) > max_keep else []
    for ckpt in to_delete:
        for path in [ckpt,
                     ckpt.replace('.pth', '_inference.pth'),
                     ckpt.replace('.pth', '_trainable.pth')]:
            if os.path.exists(path):
                os.remove(path)


def save_checkpoint(model, optimizer, scheduler, step, opt,
                    save_path, is_ddp=False):
    """
    Save training checkpoint.

    Saves a checkpoint compatible with generate.py's load_weight() method,
    which loads params by name matching. Wav2Vec2 weights are excluded
    (they're loaded from pretrained directories at runtime).

    Also saves a lightweight trainable-only checkpoint for space efficiency.

    Checkpoint contents:
        - step: training progress
        - model_state_dict: all non-wav2vec2 model params
        - optimizer_state_dict: optimizer state for resuming
        - scheduler_state_dict: LR scheduler state
        - opt: full training options for reproducibility

    Also saves:
        - *_inference.pth: flat param→tensor dict compatible with generate.py
        - *_trainable.pth: lightweight checkpoint with only trainable params
    """
    raw_model = model.module if is_ddp else model

    # Full training checkpoint (for resume)
    # Exclude wav2vec2 weights — they're >300MB and loaded from pretrained dir
    model_state = {
        k: v.cpu()
        for k, v in raw_model.state_dict().items()
        if 'wav2vec2' not in k
    }

    # Capture current wandb run ID so it can be resumed
    wandb_run_id = None
    if wandb.run is not None:
        wandb_run_id = wandb.run.id

    checkpoint = {
        'step':                 step,
        'model_state_dict':     model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'opt':                  vars(opt),
        'wandb_run_id':         wandb_run_id,
    }
    torch.save(checkpoint, save_path)

    # Inference-compatible checkpoint (flat dict for generate.py's load_weight)
    # generate.py iterates model.named_parameters() and looks up keys directly
    # in the state_dict, so we save a flat {param_name: tensor} dict.
    inference_path = save_path.replace('.pth', '_inference.pth')
    torch.save(model_state, inference_path)

    # Lightweight checkpoint with only trainable params
    trainable_state = {
        name: param.cpu()
        for name, param in raw_model.named_parameters()
        if param.requires_grad
    }
    light_path = save_path.replace('.pth', '_trainable.pth')
    torch.save({
        'step':                  step,
        'trainable_state_dict':  trainable_state,
    }, light_path)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                         MAIN TRAINING LOOP                          ║
# ╚══════════════════════════════════════════════════════════════════════╝

def main():
    """
    Main training loop for FLOAT Flow Matching Transformer.

    Implements the complete training procedure from the FLOAT paper:
        - Conditional Flow Matching with Optimal Transport paths (Eq. 11)
        - Velocity Consistency regularization (Eq. 12)
        - Classifier-Free Guidance training via conditioning dropout (Sec 3.4)
        - Autoregressive chunk-based context conditioning (Sec 3.3)
        - Frame-wise adaptive LayerNorm conditioning (Sec 3.2)

    Supports:
        - Single-GPU and multi-GPU (DDP via torchrun)
        - Mixed precision (fp16) via --fp16
        - 256x256 and 512x512 resolution via --input_size
        - Dummy data for shape verification via --use_dummy_data
        - Checkpoint resume via --resume_path
    """
    # ---- Parse arguments ----
    opt = TrainOptions().parse()

    # ---- Distributed setup ----
    rank, local_rank, world_size, is_ddp = setup_distributed()
    opt.rank = local_rank       # Required by FMT for alignment_mask device placement
    opt.ngpus = world_size
    device = torch.device(f'cuda:{local_rank}')
    is_main = (rank == 0)

    # ---- Create experiment directory ----
    exp_dir  = os.path.join(opt.save_dir, opt.exp_name)
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    if is_main:
        os.makedirs(ckpt_dir, exist_ok=True)
        with open(os.path.join(exp_dir, 'train_options.json'), 'w') as f:
            json.dump(vars(opt), f, indent=4)

        print()
        print("=" * 72)
        print("  FLOAT Training — Flow Matching Transformer (FMT)")
        print("=" * 72)
        print(f"  Experiment:    {opt.exp_name}")
        print(f"  Save dir:      {exp_dir}")
        print(f"  Input size:    {opt.input_size}x{opt.input_size}")
        print(f"  Batch size:    {opt.batch_size} x {world_size} GPU(s) "
              f"= {opt.batch_size * world_size} effective")
        print(f"  LR:            {opt.learning_rate}  (constant, no warmup/decay — paper Sec 5.2)")
        print(f"  Lambda_OT:     {opt.lambda_ot}   (OT flow matching, Eq. 11)")
        print(f"  Lambda_vel:    {opt.lambda_vel}  (velocity consistency, Eq. 12)")
        print(f"  CFG dropout:   audio={opt.audio_dropout_prob}, "
              f"ref={opt.ref_dropout_prob}, emotion={opt.emotion_dropout_prob}")
        print(f"  FP16:          {opt.fp16}")
        print(f"  Dummy data:    {opt.use_dummy_data}")
        print(f"  FMT:           depth={opt.fmt_depth}, heads={opt.num_heads}, "
              f"hidden={opt.dim_h}, mlp_ratio={opt.mlp_ratio}")
        print(f"  Latent dims:   dim_w={opt.dim_w}, dim_a={opt.dim_a}, "
              f"dim_m={opt.dim_m}, dim_e={opt.dim_e}")
        print("=" * 72)

    # ── Diagnostic: confirm which source files are loaded (rank-0 only) ───────
    if is_main:
        import inspect as _inspect
        def _safe_getfile(obj):
            try:
                return _inspect.getfile(obj)
            except (TypeError, OSError):
                # torch.package imports appear as built-in — report module path instead
                mod = getattr(obj, '__module__', None)
                return f"<torch.package> module={mod}" if mod else "<unknown>"
        print()
        print("┌─ [train.py] Source file audit ─────────────────────────────────────────")
        print(f"│  [FLOAT] Generator    : {_safe_getfile(Generator)}")
        _Encoder = Generator.__init__.__globals__.get('Encoder')
        print(f"│  [LIA]   Encoder      : {_safe_getfile(_Encoder) if _Encoder else '<not found in Generator globals>'}")
        print(f"│  [FLOAT] train.py     : {os.path.abspath(__file__)}")
        print("└────────────────────────────────────────────────────────────────────────")
        input("  Press Enter to start training... ")
        print()
    # ─────────────────────────────────────────────────────────────────────────

    # ---- Seed for reproducibility ----
    torch.manual_seed(opt.seed)
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.seed)

    # ---- Create dataset ----
    if is_main:
        print("\n[Data] Building dataset...")

    if opt.use_dummy_data:
        train_dataset = DummyFLOATDataset(opt, num_samples=200)
        test_dataset  = DummyFLOATDataset(opt, num_samples=40)
    else:
        # load_frames=False for train: skip the 50 driving PNG reads per sample
        # (driving frames are only needed for log_val_images display, not training)
        train_dataset = FLOATDataset(opt, split='train', load_frames=False)
        # load_frames=True for test: val visualization needs real driving frames
        test_dataset  = FLOATDataset(opt, split='test',  load_frames=True)

    if len(train_dataset) == 0:
        print("[ERROR] Training dataset is empty. Check --data_root and --datasets paths.")
        sys.exit(1)
    if len(test_dataset) == 0:
        print("[WARNING] Test dataset is empty. Validation will be skipped.")

    # ---- Write train/test split listing to a text file ----
    if is_main and not opt.use_dummy_data:
        split_path = os.path.join(exp_dir, 'train_test_split.txt')
        with open(split_path, 'w') as f:
            f.write(f"FLOAT Train/Test Split\n")
            f.write(f"={'=' * 70}\n")
            f.write(f"Date:        {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Datasets:    {opt.datasets}\n")
            f.write(f"Train ratio: {opt.train_ratio}\n")
            f.write(f"Train clips: {len(train_dataset)}\n")
            f.write(f"Test clips:  {len(test_dataset)}\n")
            f.write(f"={'=' * 70}\n\n")

            f.write(f"TRAIN ({len(train_dataset)} clips)\n")
            f.write(f"{'-' * 70}\n")
            for vid_path, latent_path, audio_path, n_frames in train_dataset.clips:
                vid_name = os.path.basename(vid_path)
                dataset_name = vid_path.split(os.sep)[-3]  # e.g. HDTF, RAVDESS, VFHQ
                f.write(f"  [{dataset_name}] {vid_name}  ({n_frames} frames)  audio={os.path.basename(audio_path)}\n")

            f.write(f"\nTEST ({len(test_dataset)} clips)\n")
            f.write(f"{'-' * 70}\n")
            for vid_path, latent_path, audio_path, n_frames in test_dataset.clips:
                vid_name = os.path.basename(vid_path)
                dataset_name = vid_path.split(os.sep)[-3]
                f.write(f"  [{dataset_name}] {vid_name}  ({n_frames} frames)  audio={os.path.basename(audio_path)}\n")

            # ---- Video generation reference clip ----
            if len(test_dataset) > 0:
                ref_vid_path, ref_latent_path, ref_audio_path, ref_n_frames = test_dataset.clips[0]
                ref_vid_name     = os.path.basename(ref_vid_path)
                ref_dataset_name = ref_vid_path.split(os.sep)[-3]
                ref_duration_s   = ref_n_frames / opt.fps
                f.write(f"\n{'=' * 70}\n")
                f.write(f"VIDEO GENERATION REFERENCE (wandb: video/sample every video_freq steps)\n")
                f.write(f"{'-' * 70}\n")
                f.write(f"  Dataset:  {ref_dataset_name}\n")
                f.write(f"  Video:    {ref_vid_name}\n")
                f.write(f"  Frames:   {ref_n_frames} ({ref_duration_s:.1f}s @ {opt.fps}fps)\n")
                f.write(f"  Source:   {ref_vid_path}/0000000.png  (first frame)\n")
                f.write(f"  Audio:    {ref_audio_path}  (full clip)\n")
                f.write(f"  Latents:  {ref_latent_path}\n")
                f.write(f"  Compare manually:\n")
                f.write(f"    python generate.py --ref_path {ref_vid_path}/0000000.png \\\\\n")
                f.write(f"      --audio_path {ref_audio_path} \\\\\n")
                f.write(f"      --res_video_path ./compare_step<N>.mp4\n")
                f.write(f"{'=' * 70}\n")

        print(f"  [Split] Train/test listing saved to: {split_path}")

    if is_ddp:
        sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
    else:
        sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=opt.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=opt.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(opt.num_workers > 0),
        multiprocessing_context='spawn' if opt.num_workers > 0 else None,
    )

    # Test / validation loader (no DDP sampler — runs on main process only)
    # num_workers=0: test loader is only accessed once every display_freq steps.
    # Background workers would prefetch full driving-frame batches (50×3×512×512 each)
    # into shared memory and hold them for hundreds of steps, causing RAM OOM kills.
    # Synchronous loading in the main process is fine given the infrequent access pattern.
    test_loader = DataLoader(
        test_dataset,
        batch_size=max(1, opt.batch_size // 2),
        shuffle=False,
        num_workers=2,  # Use a small number of workers to avoid OOM; adjust as needed
        pin_memory=False,
        drop_last=True,
        persistent_workers=False,
        multiprocessing_context=None,
    ) if len(test_dataset) > 0 else None

    # Infinite test iterator (like LIA's sample_data)
    def _cycle(loader):
        while True:
            for batch in loader:
                yield batch

    test_iter = _cycle(test_loader) if test_loader is not None else None

    # ---- Build model ----
    if is_main:
        print("\n[Model] Building FLOAT model...")

    model = FLOAT(opt)

    # Load frozen motion autoencoder weights (from LIA@256 or float.pth@512)
    if opt.motion_ae_ckpt_path:
        load_motion_ae_weights(model, opt.motion_ae_ckpt_path, device)
    elif not opt.use_dummy_data:
        print("  [WARNING] No --motion_ae_ckpt_path specified.")
        print("  [WARNING] Motion autoencoder is randomly initialized.")
        print("  [WARNING] Training will run but produce meaningless results.")

    # ---- Freeze non-trainable components ----
    # Motion autoencoder: already frozen in FLOAT.__init__ via requires_grad_(False)
    # Emotion encoder: freeze all parameters
    model.emotion_encoder.requires_grad_(False)
    model.emotion_encoder.eval()

    # Audio encoder: freeze Wav2Vec2 backbone, keep projection trainable
    for param in model.audio_encoder.wav2vec2.parameters():
        param.requires_grad = False
    model.audio_encoder.wav2vec2.eval()
    # audio_projection layers remain trainable (requires_grad=True by default)

    # Move to device
    model = model.to(device)

    # Print parameter counts
    if is_main:
        total_params     = sum(p.numel() for p in model.parameters())
        trainable_list   = get_trainable_params(model)
        trainable_count  = sum(p.numel() for p in trainable_list)
        frozen_count     = total_params - trainable_count
        print(f"  Total params:     {total_params / 1e6:.2f}M")
        print(f"  Trainable params: {trainable_count / 1e6:.2f}M  "
              f"(FMT + AudioProjection)")
        print(f"  Frozen params:    {frozen_count / 1e6:.2f}M  "
              f"(MotionAE + Wav2Vec2 + EmotionEncoder)")

    # ---- Wrap with DDP ----
    if is_ddp:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,  # Frozen components not in forward graph
        )

    # ---- Optimizer: Adam on trainable params only (Sec 5.2) ----
    raw_model = model.module if is_ddp else model
    trainable_params = get_trainable_params(raw_model)

    optimizer = torch.optim.Adam(
        trainable_params,
        lr=opt.learning_rate,           # Paper: 1e-5
        betas=(0.9, 0.999),
        weight_decay=opt.weight_decay,  # Paper: 0 (plain Adam)
    )

    # ---- LR Scheduler: constant (strict paper replication, Sec 5.2) ----
    # Paper specifies Adam with lr=1e-5 only — no warmup or decay mentioned.
    total_steps = opt.total_steps
    scheduler = get_constant_lr_scheduler(optimizer)

    # ---- Mixed precision ----
    scaler = GradScaler() if opt.fp16 else None

    # ---- Resume from checkpoint ----
    global_step = 0

    # ---- Wandb run ID tracking for resume ----
    wandb_run_id = opt.wandb_run_id

    if opt.resume_path and os.path.exists(opt.resume_path):
        if is_main:
            print(f"\n[Resume] Loading checkpoint: {opt.resume_path}")

        ckpt = torch.load(opt.resume_path, map_location=device, weights_only=False)

        # Load model weights (non-strict to handle missing wav2vec2 keys)
        missing, unexpected = raw_model.load_state_dict(
            ckpt['model_state_dict'], strict=False
        )
        if is_main:
            print(f"  Loaded model state (missing={len(missing)}, "
                  f"unexpected={len(unexpected)})")

        # Restore optimizer and scheduler
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])

        global_step = ckpt.get('step', 0)

        # Restore wandb run ID from checkpoint if not manually specified
        if wandb_run_id is None and ckpt.get('wandb_run_id') is not None:
            wandb_run_id = ckpt['wandb_run_id']

        if is_main:
            print(f"  Resumed from step={global_step}")
            if wandb_run_id:
                print(f"  Resuming wandb run: {wandb_run_id}")

        del ckpt
        torch.cuda.empty_cache()

    # ---- Wandb initialization (main process only) ----
    if is_main:
        if opt.wandb_api_key:
            wandb.login(key=opt.wandb_api_key)

        wandb.init(
            id=wandb_run_id,
            resume="allow",
            entity=opt.wandb_entity,
            project=opt.wandb_project,
            name=opt.exp_name,
            config={
                'total_steps':     opt.total_steps,
                'batch_size':      opt.batch_size,
                'learning_rate':   opt.learning_rate,
                'input_size':      opt.input_size,
                'lambda_ot':       opt.lambda_ot,
                'lambda_vel':      opt.lambda_vel,
                'warmup_steps':    opt.warmup_steps,
                'fmt_depth':       opt.fmt_depth,
                'num_heads':       opt.num_heads,
                'dim_w':           opt.dim_w,
                'dim_a':           opt.dim_a,
                'dim_h':           opt.dim_h,
                'dim_m':           opt.dim_m,
                'dim_e':           opt.dim_e,
                'datasets':        opt.datasets,
                'fp16':            opt.fp16,
                'world_size':      world_size,
            },
            dir=exp_dir,
        )
        print(f"  [Wandb] Initialized — run: {wandb.run.name} ({wandb.run.id})")

    # ---- Load evaluation metric models (main process only) ----
    arcface_fn     = None
    syncnet_model  = None
    if is_main and not opt.use_dummy_data:
        # CSIM: ArcFace. If path provided it MUST load — no silent fallback.
        af_fn, has_af = _load_arcface(getattr(opt, 'arcface_ckpt_path', None), device)
        if has_af:
            arcface_fn = af_fn
            print("  [Metrics] ArcFace loaded — CSIM will be logged")
        elif getattr(opt, 'arcface_ckpt_path', None):
            raise RuntimeError(
                f"--arcface_ckpt_path was provided ({opt.arcface_ckpt_path}) but ArcFace failed to load. "
                f"Install insightface (pip install insightface onnxruntime-gpu) or fix the .pth path."
            )
        else:
            print("  [Metrics] ArcFace not configured — CSIM skipped (pass --arcface_ckpt_path to enable)")

        # LSE: SyncNet. If path provided it MUST load.
        sn_model, has_sn = _load_syncnet(getattr(opt, 'syncnet_ckpt_path', None), device)
        if has_sn:
            syncnet_model = sn_model
            print("  [Metrics] SyncNet loaded — LSE-D/LSE-C will be logged")
        elif getattr(opt, 'syncnet_ckpt_path', None):
            raise RuntimeError(
                f"--syncnet_ckpt_path was provided ({opt.syncnet_ckpt_path}) but SyncNet failed to load. "
                f"Check the checkpoint file and SyncNet architecture compatibility."
            )
        else:
            print("  [Metrics] SyncNet not configured — LSE skipped (pass --syncnet_ckpt_path to enable)")

        fid_accum_freq = getattr(opt, 'fid_accum_freq', 50000)
        if fid_accum_freq > 0:
            print(f"  [Metrics] FID enabled — full test-set pass every {fid_accum_freq} steps")
        else:
            print("  [Metrics] FID disabled (--fid_accum_freq 0)")

    # ---- Training loop ----
    if is_main:
        print(f"\n{'=' * 72}")
        print(f"  Starting training: {total_steps} total steps")
        print(f"{'=' * 72}\n")

    # ---- Fixed val clip for consistent video generation ----
    # Store the clip paths (not a batch tensor) so we can load the FULL audio at
    # inference time — not just the 2-second DataLoader window.
    # Always test_dataset.clips[0]: same source + audio every video_freq trigger.
    if is_main and not opt.use_dummy_data and len(test_dataset) > 0:
        _clip = test_dataset.clips[0]  # (vid_path, latent_path, audio_path, n_frames)
        fixed_val_clip = (_clip[0], _clip[2], _clip[3])  # (vid_path, audio_path, n_frames)
    else:
        fixed_val_clip = None

    pbar = tqdm(
        total=total_steps,
        initial=global_step,
        desc='Training',
        dynamic_ncols=True,
        disable=not is_main,
    )

    pass_idx = 0  # counts full passes over the dataset (for DDP sampler shuffling)

    while global_step < total_steps:
        if is_ddp:
            sampler.set_epoch(pass_idx)  # different shuffle each pass

        # Set training mode (but keep frozen components in eval)
        model.train()
        raw_model = model.module if is_ddp else model
        raw_model.motion_autoencoder.eval()
        raw_model.emotion_encoder.eval()
        raw_model.audio_encoder.wav2vec2.eval()

        for batch_idx, batch in enumerate(train_loader):
            if global_step >= total_steps:
                break
            step_start = time.time()

            # ---- Forward + Loss ----
            loss, metrics = training_step(model, batch, opt, device, scaler)

            # ---- Backward ----
            optimizer.zero_grad()

            if scaler is not None:
                # Mixed precision backward
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                # Gradient clipping (max_grad_norm from BaseOptions, default 1.0)
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, opt.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                # Standard backward
                loss.backward()
                # Gradient clipping (Sec 4.1 — prevents training instability)
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, opt.max_grad_norm
                )
                optimizer.step()

            scheduler.step()
            global_step += 1
            pbar.update(1)

            # ---- Logging (wandb + console every step) ----
            if is_main:
                step_time = time.time() - step_start
                lr = optimizer.param_groups[0]['lr']

                wandb.log({
                    'train/loss':         metrics['loss'],
                    'train/L_OT':         metrics['L_OT'],
                    'train/L_OT_current': metrics['L_OT_current'],
                    'train/L_OT_context': metrics['L_OT_context'],
                    'train/L_vel':        metrics['L_vel'],
                    'train/lr':           lr,
                    'train/step_time':    step_time,
                    'step':               global_step,
                })

                pbar.set_postfix(
                    loss=f"{metrics['loss']:.4f}",
                    L_OT=f"{metrics['L_OT']:.4f}",
                    L_vel=f"{metrics['L_vel']:.4f}",
                    lr=f"{lr:.2e}",
                )
                tqdm.write(
                    f"[S{global_step:07d}/{total_steps}] "
                    f"loss={metrics['loss']:.4f}  "
                    f"L_OT={metrics['L_OT']:.4f}  "
                    f"L_vel={metrics['L_vel']:.4f}  "
                    f"lr={lr:.2e}  "
                    f"t={step_time:.2f}s"
                )

            # ---- Periodic validation (like LIA display_freq) ----
            if is_main and test_iter is not None and global_step % opt.display_freq == 0:
                model.eval()
                # Val uses one batch: batch_size = max(1, opt.batch_size // 2) clips
                # Each clip has 4 decoded frames (n_vis_frames=4) → total decoded image pairs
                val_n_samples = max(1, opt.batch_size // 2)
                tqdm.write(
                    f"  [VAL S{global_step:07d}] Running val on {val_n_samples} clip(s) "
                    f"× 4 vis frames each (= {val_n_samples * 4} decoded image pairs for metrics)"
                )
                with torch.no_grad():
                    test_batch = next(test_iter)
                    _, val_metrics = training_step(model, test_batch, opt, device, scaler=None)

                    # Image logging + FLOAT-specific paper-proxy metrics:
                    #   PSNR↑, SSIM↑, LPIPS↓ : measure FMT prediction quality
                    #     (pred = decoded from x_1_pred ODE output; gt = decoded from GT latents)
                    #   Latent_L2↓ : RMSE of FMT predicted latents vs GT in motion latent space
                    # Note: Full paper Table 1 metrics (FID, FVD, CSIM, E-FID, P-FID, LSE-D, LSE-C)
                    #   require offline evaluation sets — run separately via eval scripts.
                    # Skipped for dummy data (randomly-initialized motion AE produces noise)
                    img_metrics = {}
                    if not opt.use_dummy_data:
                        img_metrics = log_val_images(
                            model, test_batch, opt, device, global_step,
                            arcface_fn=arcface_fn,
                            syncnet_model=syncnet_model,
                        )

                # ---- FID: full test-set pass at current checkpoint ----
                fid_accum_freq = getattr(opt, 'fid_accum_freq', 50000)
                if (is_main and fid_accum_freq > 0
                        and not opt.use_dummy_data
                        and test_loader is not None
                        and global_step % fid_accum_freq == 0
                        and global_step > 0):
                    model.eval()
                    fid_val = compute_fid_on_test_set(
                        model, test_loader, opt, device, global_step
                    )
                    if fid_val is not None:
                        wandb.log({'val/fid': fid_val, 'step': global_step})
                        tqdm.write(f"  [VAL FID S{global_step:07d}] fid={fid_val:.2f}")


                lpips_str = f"  lpips={img_metrics['lpips']:.4f}" if 'lpips' in img_metrics else ''
                psnr_str  = f"  psnr={img_metrics.get('psnr', float('nan')):.2f}dB" if img_metrics else ''
                ssim_str  = f"  ssim={img_metrics.get('ssim', float('nan')):.4f}" if img_metrics else ''
                lat_str   = f"  latL2={img_metrics.get('latent_l2', float('nan')):.4f}" if img_metrics else ''
                tqdm.write(
                    f"  [VAL S{global_step:07d}] "
                    f"val_loss={val_metrics['loss']:.4f}  "
                    f"val_L_OT={val_metrics['L_OT']:.4f}  "
                    f"val_L_vel={val_metrics['L_vel']:.4f}"
                    f"{psnr_str}{ssim_str}{lpips_str}{lat_str}"
                )

                wandb.log({
                    'val/loss':         val_metrics['loss'],
                    'val/L_OT':         val_metrics['L_OT'],
                    'val/L_OT_current': val_metrics['L_OT_current'],
                    'val/L_OT_context': val_metrics['L_OT_context'],
                    'val/L_vel':        val_metrics['L_vel'],
                    'step':             global_step,
                })

                # Restore training mode
                model.train()
                raw_model = model.module if is_ddp else model
                raw_model.motion_autoencoder.eval()
                raw_model.emotion_encoder.eval()
                raw_model.audio_encoder.wav2vec2.eval()

            # ---- Periodic checkpoint ----
            if is_main and global_step % opt.save_interval == 0:
                save_path = os.path.join(
                    ckpt_dir, f'float_step{global_step:07d}.pth'
                )
                save_checkpoint(
                    model, optimizer, scheduler,
                    global_step, opt, save_path, is_ddp
                )
                tqdm.write(f"  [Save] Checkpoint saved: {save_path}")
                prune_checkpoints(ckpt_dir, 'float_step', max_keep=10)

            # ---- Periodic video generation ----
            if (is_main and fixed_val_clip is not None
                    and opt.video_freq > 0
                    and global_step % opt.video_freq == 0):
                model.eval()
                with torch.no_grad():
                    log_val_video(model, fixed_val_clip, opt, device, global_step)
                tqdm.write(f"  [Video] Val video logged at step {global_step}")
                model.train()
                raw_model = model.module if is_ddp else model
                raw_model.motion_autoencoder.eval()
                raw_model.emotion_encoder.eval()
                raw_model.audio_encoder.wav2vec2.eval()

        pass_idx += 1

    pbar.close()

    # ---- Final checkpoint ----
    if is_main:
        final_path = os.path.join(ckpt_dir, 'float_final.pth')
        save_checkpoint(
            model, optimizer, scheduler,
            global_step, opt, final_path, is_ddp
        )
        print(f"\n{'=' * 72}")
        print(f"  Training complete!")
        print(f"  Total steps: {global_step}")
        print(f"  Final ckpt:  {final_path}")
        print(f"{'=' * 72}")

    # ---- Cleanup ----
    if is_main:
        wandb.finish()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
