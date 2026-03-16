"""
FLOAT Model Architecture Inspector
===================================
Uses torchinfo to print layer-by-layer shapes, param counts, and memory
for every sub-module in the FLOAT system.

Install:
    pip install torchinfo

Run:
    # CPU (no checkpoints needed for Generator + FMT)
    python inspect_model.py

    # With pretrained audio encoders (needs checkpoints/)
    python inspect_model.py --with_audio

    # Specific input size
    python inspect_model.py --input_size 256
"""

import argparse
import sys
import torch
import torch.nn as nn

# ── torchinfo ──────────────────────────────────────────────────────────────────
try:
    from torchinfo import summary
except ImportError:
    print("[ERROR] torchinfo not installed.  Run:  pip install torchinfo")
    sys.exit(1)

# ── project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, ".")   # run from FLOAT/
from models.float.FMT import FlowMatchingTransformer
from models.float.generator import Generator

# ── helpers ────────────────────────────────────────────────────────────────────
COLS = ["input_size", "output_size", "num_params", "mult_adds"]
DIV  = "=" * 90


def section(title: str):
    print(f"\n{DIV}")
    print(f"  {title}")
    print(DIV)


def make_opt(input_size=512):
    """Build a minimal opt namespace matching BaseOptions defaults."""
    p = argparse.Namespace(
        # dimensions
        input_size       = input_size,
        style_dim        = 512,
        dim_w            = 512,
        dim_a            = 512,
        dim_h            = 1024,
        dim_m            = 20,
        dim_e            = 7,
        # FMT
        fmt_depth        = 8,
        num_heads        = 8,
        mlp_ratio        = 4.0,
        attention_window = 2,
        num_prev_frames  = 10,
        # audio
        fps              = 25.0,
        sampling_rate    = 16000,
        wav2vec_sec      = 2.0,
        only_last_features = False,
        # dropout
        audio_dropout_prob   = 0.1,
        ref_dropout_prob     = 0.1,
        emotion_dropout_prob = 0.1,
        # ODE / CFG
        ode_atol             = 1e-5,
        ode_rtol             = 1e-5,
        torchdiffeq_ode_method = "euler",
        nfe                  = 10,
        a_cfg_scale          = 2.0,
        r_cfg_scale          = 1.0,
        e_cfg_scale          = 1.0,
        fix_noise_seed       = False,
        seed                 = 15,
        # pretrained paths (used only when --with_audio is set)
        wav2vec_model_path        = "./checkpoints/wav2vec2-base-960h",
        audio2emotion_path        = "./checkpoints/wav2vec-english-speech-emotion-recognition",
        # misc
        rank                 = "cpu",
        no_learned_pe        = False,
        average_emotion      = False,
    )
    return p


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  1. Generator  (Motion Autoencoder — Stage 1, Frozen during training)       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def inspect_generator(opt, device):
    section("1. Generator  —  Motion Autoencoder (LIA)  [FROZEN in training]")
    print(f"   Input size : {opt.input_size}×{opt.input_size}")
    print(f"   style_dim  : {opt.style_dim}   |   motion_dim : {opt.dim_m}\n")

    G = Generator(
        size             = opt.input_size,
        style_dim        = opt.style_dim,
        motion_dim       = opt.dim_m,
    ).to(device).eval()

    B, C, H, W = 1, 3, opt.input_size, opt.input_size
    img_src = torch.randn(B, C, H, W, device=device)
    img_drv = torch.randn(B, C, H, W, device=device)

    summary(
        G,
        input_data   = [img_src, img_drv],       # forward(img_source, img_drive)
        col_names    = COLS,
        depth        = 5,
        device       = device,
        verbose      = 1,
    )

    # Also show encoder and decoder separately
    section("1a. Generator — Encoder only  (image → motion representation)")
    summary(
        G.enc,
        input_data = [img_src, img_drv],         # enc(img_source, img_drive)
        col_names  = COLS,
        depth      = 4,
        device     = device,
        verbose    = 1,
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  2. FlowMatchingTransformer  (FMT — Core of Stage 2, Trainable)             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def inspect_fmt(opt, device):
    section("2. FlowMatchingTransformer  (FMT)  [TRAINABLE]")

    L  = int(opt.wav2vec_sec * opt.fps)     # 50 frames / clip
    Lp = opt.num_prev_frames                # 10 prev frames
    Ltot = L + Lp                           # 60 total

    print(f"   hidden_size  : {opt.dim_h}")
    print(f"   fmt_depth    : {opt.fmt_depth}  |  num_heads : {opt.num_heads}")
    print(f"   L (clip)     : {L}  |  L' (prev) : {Lp}  |  L_total : {Ltot}")
    print(f"   dim_w        : {opt.dim_w}  |  dim_e : {opt.dim_e}\n")

    fmt = FlowMatchingTransformer(opt).to(device).eval()

    B = 1
    # Dummy inputs matching train_step shapes
    t      = torch.rand(B, device=device)                          # (B,)
    x_t    = torch.randn(B, L,  opt.dim_w, device=device)         # (B, L,  512)
    wa     = torch.randn(B, L,  opt.dim_w, device=device)         # (B, L,  512)
    wr     = torch.randn(B, opt.dim_w,     device=device)         # (B,     512)
    we     = torch.randn(B, 1,  opt.dim_e, device=device)         # (B, 1,  7)
    prev_x = torch.zeros(B, Lp, opt.dim_w, device=device)         # (B, L', 512)
    prev_wa= torch.zeros(B, Lp, opt.dim_w, device=device)         # (B, L', 512)

    summary(
        fmt,
        input_data = dict(
            t        = t,
            x        = x_t,
            wa       = wa,
            wr       = wr,
            we       = we,
            prev_x   = prev_x,
            prev_wa  = prev_wa,
            train    = True,
        ),
        col_names  = COLS,
        depth      = 4,
        device     = device,
        verbose    = 1,
    )

    print("\n[FMT  I/O  Summary]")
    print(f"  Input  x_t    : (B={B}, L={L},  dim_w={opt.dim_w})")
    print(f"  Input  wa     : (B={B}, L={L},  dim_w={opt.dim_w})")
    print(f"  Input  wr     : (B={B},          dim_w={opt.dim_w})")
    print(f"  Input  we     : (B={B}, 1,       dim_e={opt.dim_e})")
    print(f"  Input  prev_x : (B={B}, L'={Lp}, dim_w={opt.dim_w})")
    print(f"  Output v_pred : (B={B}, L+L'={Ltot}, dim_w={opt.dim_w})")
    print(f"  Loss slice    : v_pred[:, {Lp}:, :]  →  (B={B}, L={L}, {opt.dim_w})")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  3. AudioEncoder  (needs pretrained Wav2Vec2 — requires checkpoints/)       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def inspect_audio_encoder(opt, device):
    section("3. AudioEncoder  [audio_projection TRAINABLE, Wav2Vec2 FROZEN]")
    try:
        from models.float.FLOAT import AudioEncoder
        ae = AudioEncoder(opt).to(device).eval()

        L  = int(opt.wav2vec_sec * opt.fps)     # 50
        Lp = opt.num_prev_frames                # 10
        clip_samples = int(L  * opt.sampling_rate / opt.fps)   # 32000
        prev_samples = int(Lp * opt.sampling_rate / opt.fps)   # 6400

        clip_audio = torch.randn(1, clip_samples, device=device)
        prev_audio = torch.randn(1, prev_samples, device=device)

        print(f"   clip_audio shape : (1, {clip_samples})   [L={L} frames @ {opt.sampling_rate}Hz]")
        print(f"   prev_audio shape : (1, {prev_samples})   [L'={Lp} frames @ {opt.sampling_rate}Hz]\n")

        summary(
            ae,
            input_data = [clip_audio, prev_audio],     # forward(a, prev_a)
            col_names  = COLS,
            depth      = 4,
            device     = device,
            verbose    = 1,
        )
        print(f"\n  Output wa_full : (1, {L+Lp}, {opt.dim_w})   →  split into prev_wa + wa")

    except Exception as e:
        print(f"  [SKIPPED] Could not load AudioEncoder: {e}")
        print("  → Run with --with_audio and ensure checkpoints/wav2vec2-base-960h exists.\n")
        _print_audio_encoder_manual(opt)


def _print_audio_encoder_manual(opt):
    """Prints the audio_projection sub-module manually without Wav2Vec2."""
    from models.float.FLOAT import AudioEncoder
    import torch.nn as nn
    audio_input_dim = 768 if opt.only_last_features else 12 * 768   # 9216

    proj = nn.Sequential(
        nn.Linear(audio_input_dim, opt.dim_w),
        nn.LayerNorm(opt.dim_w),
        nn.SiLU(),
    ).to("cpu")

    print("\n  [audio_projection sub-module only — Wav2Vec2 omitted]")
    print(f"  Input from Wav2Vec2 : (B, L={int(opt.wav2vec_sec*opt.fps)}, {audio_input_dim})  [12 layers × 768]")
    summary(
        proj,
        input_size = (1, int(opt.wav2vec_sec * opt.fps), audio_input_dim),
        col_names  = COLS,
        depth      = 2,
        verbose    = 1,
    )
    print(f"  Output wa           : (B, L, dim_w={opt.dim_w})")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  4. Audio2Emotion  (needs pretrained model — requires checkpoints/)         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def inspect_audio2emotion(opt, device):
    section("4. Audio2Emotion  (Wav2Vec2ForSpeechClassification)  [FROZEN]")
    try:
        from models.float.FLOAT import Audio2Emotion
        a2e = Audio2Emotion(opt).to(device).eval()

        clip_samples = int(opt.wav2vec_sec * opt.sampling_rate)   # 32000
        a = torch.randn(1, clip_samples, device=device)

        summary(
            a2e.wav2vec2_for_emotion,
            input_data = [a],
            col_names  = COLS,
            depth      = 3,
            device     = device,
            verbose    = 1,
        )
        print(f"\n  Input  a  : (1, {clip_samples})   Output logits : (1, 7)")
        print(f"  Labels    : angry, disgust, fear, happy, neutral, sad, surprise")

    except Exception as e:
        print(f"  [SKIPPED] Could not load Audio2Emotion: {e}")
        print("  → Run with --with_audio and ensure checkpoints/wav2vec-english-speech-emotion-recognition exists.\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  5. Full FLOAT Pipeline  (data-flow summary, no ODE needed)                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def print_full_pipeline(opt):
    B  = 1
    L  = int(opt.wav2vec_sec * opt.fps)     # 50
    Lp = opt.num_prev_frames                # 10
    H  = W = opt.input_size
    sr = opt.sampling_rate

    section("5. Full FLOAT Training Data-Flow  (tensor shapes per step)")
    rows = [
        ("DataLoader outputs",         "",                                        ""),
        ("  source",                   f"(B={B}, 3, {H}, {W})",                  "reference portrait"),
        ("  driving",                  f"(B={B}, L={L}, 3, {H}, {W})",           "ground-truth frames"),
        ("  prev_frames",              f"(B={B}, L'={Lp}, 3, {H}, {W})",         "autoregressive context"),
        ("  clip_audio",               f"(B={B}, {int(L*sr/opt.fps)})",           "2s raw waveform @16kHz"),
        ("  prev_audio",               f"(B={B}, {int(Lp*sr/opt.fps)})",         "0.4s prev waveform"),
        ("",                           "",                                        ""),
        ("Frozen Motion-AE encode",    "",                                        ""),
        ("  x_1  (GT latents)",        f"(B={B}, L={L},   dim_w={opt.dim_w})",   "target motion latents"),
        ("  prev_x",                   f"(B={B}, L'={Lp}, dim_w={opt.dim_w})",   "prev motion latents"),
        ("  wr",                       f"(B={B},           dim_w={opt.dim_w})",   "reference motion"),
        ("",                           "",                                        ""),
        ("AudioEncoder (proj trains)", "",                                        ""),
        ("  wa_full",                  f"(B={B}, L+L'={L+Lp}, dim_a={opt.dim_a})","audio features"),
        ("  wa  (current)",            f"(B={B}, L={L},  dim_a={opt.dim_a})",    "current audio cond"),
        ("  prev_wa",                  f"(B={B}, L'={Lp}, dim_a={opt.dim_a})",   "prev audio cond"),
        ("",                           "",                                        ""),
        ("Frozen Audio2Emotion",       "",                                        ""),
        ("  we",                       f"(B={B}, 1, dim_e={opt.dim_e})",          "7-class emotion probs"),
        ("",                           "",                                        ""),
        ("Flow Matching (OT path)",    "",                                        ""),
        ("  t",                        f"(B={B},)",                               "t ~ U(0,1)"),
        ("  x_0",                      f"(B={B}, L={L},  {opt.dim_w})",           "noise ~ N(0,I)"),
        ("  x_t = (1-t)x_0 + t·x_1",  f"(B={B}, L={L},  {opt.dim_w})",           "OT interpolation"),
        ("  v_target = x_1 - x_0",     f"(B={B}, L={L},  {opt.dim_w})",           "GT velocity (const)"),
        ("",                           "",                                        ""),
        ("FMT forward  [TRAINABLE]",   "",                                        ""),
        ("  v_pred",                   f"(B={B}, L+L'={L+Lp}, {opt.dim_w})",     "predicted velocity"),
        ("  v_pred_current",           f"(B={B}, L={L},  {opt.dim_w})",           "[:, L':, :] slice"),
        ("",                           "",                                        ""),
        ("Losses",                     "",                                        ""),
        ("  L_cfm = MSE(v_pred, v_tgt)","scalar",                                "Eq. 11"),
        ("  L_vel = 1 - cos(v_pred, v_tgt)", "scalar",                           "Eq. 12"),
        ("  L_total = L_cfm + λ·L_vel", "scalar",                                f"λ = opt.lambda_vel"),
    ]

    col_w = [38, 32, 35]
    fmt_str = f"  {{:<{col_w[0]}}} {{:<{col_w[1]}}} {{}}"
    header = fmt_str.format("Tensor / Step", "Shape", "Notes")
    print(header)
    print("  " + "-" * (sum(col_w) + 4))
    for name, shape, note in rows:
        print(fmt_str.format(name, shape, note))


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  MAIN                                                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_size",  type=int,  default=512, choices=[256, 512])
    ap.add_argument("--with_audio",  action="store_true",
                    help="Also inspect AudioEncoder & Audio2Emotion (needs checkpoints/)")
    ap.add_argument("--device",      type=str,  default="cpu",
                    help="cpu or cuda:0")
    ap.add_argument("--depth",       type=int,  default=4,
                    help="torchinfo layer depth")
    args = ap.parse_args()

    device = args.device
    opt    = make_opt(input_size=args.input_size)
    opt.rank = device
    COLS   = ["input_size", "output_size", "num_params", "mult_adds"]

    print(f"\n{'='*90}")
    print(f"  FLOAT Model Inspector   |   input_size={opt.input_size}   |   device={device}")
    print(f"{'='*90}")

    inspect_generator(opt, device)
    inspect_fmt(opt, device)

    if args.with_audio:
        inspect_audio_encoder(opt, device)
        inspect_audio2emotion(opt, device)
    else:
        section("3 & 4. AudioEncoder / Audio2Emotion")
        print("  [SKIPPED]  Rerun with --with_audio to inspect (needs checkpoints/).")
        _print_audio_encoder_manual(opt)

    print_full_pipeline(opt)

    print(f"\n{DIV}")
    print("  Done.  Tip: pass --input_size 256 or --device cuda:0 for variants.")
    print(DIV)
