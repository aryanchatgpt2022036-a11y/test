"""
	Inference Stage 2
"""

import os, torch, random, cv2, torchvision, subprocess, librosa, datetime, tempfile, face_alignment
import numpy as np
import albumentations as A
import albumentations.pytorch.transforms as A_pytorch

from tqdm import tqdm
from pathlib import Path
from transformers import Wav2Vec2FeatureExtractor

from models.float.FLOAT import FLOAT
from options.base_options import BaseOptions


class DataProcessor:
	def __init__(self, opt):
		self.opt = opt
		self.fps = opt.fps
		self.sampling_rate = opt.sampling_rate
		self.input_size = opt.input_size

		self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False)

		# wav2vec2 audio preprocessor
		self.wav2vec_preprocessor = Wav2Vec2FeatureExtractor.from_pretrained(opt.wav2vec_model_path, local_files_only=True)

		# image transform 
		self.transform = A.Compose([
				A.Resize(height=opt.input_size, width=opt.input_size, interpolation=cv2.INTER_AREA),
				A.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
				A_pytorch.ToTensorV2(),
			])

	@torch.no_grad()
	def process_img(self, img:np.ndarray) -> np.ndarray:
		mult = 360. / img.shape[0]

		resized_img = cv2.resize(img, dsize=(0, 0), fx = mult, fy = mult, interpolation=cv2.INTER_AREA if mult < 1. else cv2.INTER_CUBIC)        
		bboxes = self.fa.face_detector.detect_from_image(resized_img)
		bboxes = [(int(x1 / mult), int(y1 / mult), int(x2 / mult), int(y2 / mult), score) for (x1, y1, x2, y2, score) in bboxes if score > 0.95]
		bboxes = bboxes[0] # Just use first bbox

		bsy = int((bboxes[3] - bboxes[1]) / 2)
		bsx = int((bboxes[2] - bboxes[0]) / 2)
		my  = int((bboxes[1] + bboxes[3]) / 2)
		mx  = int((bboxes[0] + bboxes[2]) / 2)
		
		bs = int(max(bsy, bsx) * 1.6)
		img = cv2.copyMakeBorder(img, bs, bs, bs, bs, cv2.BORDER_CONSTANT, value=0)
		my, mx  = my + bs, mx + bs  	# BBox center y, bbox center x
		
		crop_img = img[my - bs:my + bs,mx - bs:mx + bs]
		crop_img = cv2.resize(crop_img, dsize = (self.input_size, self.input_size), interpolation = cv2.INTER_AREA if mult < 1. else cv2.INTER_CUBIC)
		return crop_img

	def default_img_loader(self, path) -> np.ndarray:
		img = cv2.imread(path)
		return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

	def default_aud_loader(self, path: str) -> torch.Tensor:
		speech_array, sampling_rate = librosa.load(path, sr = self.sampling_rate)
		return self.wav2vec_preprocessor(speech_array, sampling_rate = sampling_rate, return_tensors = 'pt').input_values[0]


	def preprocess(self, ref_path:str, audio_path:str, no_crop:bool) -> dict:
		s = self.default_img_loader(ref_path)
		if not no_crop:
			s = self.process_img(s)
		s = self.transform(image=s)['image'].unsqueeze(0)
		a = self.default_aud_loader(audio_path).unsqueeze(0)
		return {'s': s, 'a': a, 'p': None, 'e': None}


class InferenceAgent:
	def __init__(self, opt):
		torch.cuda.empty_cache()
		self.opt = opt
		self.rank = opt.rank
		
		# Load Model
		self.load_model()
		self.load_weight(opt.ckpt_path, rank=self.rank, lia_ckpt_path=opt.lia_ckpt_path)
		self.G.to(self.rank)
		self.G.eval()

		# Load Data Processor
		self.data_processor = DataProcessor(opt)

	def load_model(self) -> None:
		self.G = FLOAT(self.opt)

	def load_weight(self, checkpoint_path: str, rank: int, lia_ckpt_path: str = None) -> None:
		# ── --ckpt_path format requirement ─────────────────────────────────────────
		# Expects a FLAT {param_name: tensor} dict — use *_inference.pth, NOT .pth.
		# Plain .pth has nested keys ('model_state_dict', 'step', etc.) and will
		# cause all param lookups to fail silently (model runs with random weights).
		# ───────────────────────────────────────────────────────────────────────────
		#
		# ── --lia_ckpt_path format (optional override) ─────────────────────────────
		# Used to fix checkpoints where the motion autoencoder was accidentally saved
		# with random weights. Accepts three formats (auto-detected below):
		#   Format 1: another *_inference.pth with 'motion_autoencoder.*' keys
		#   Format 2: raw LIA training checkpoint  → keys nested under 'gen'
		#   Format 3: standalone LIA export        → flat dict without 'gen' wrapper
		# ───────────────────────────────────────────────────────────────────────────
		# 1. Load the primary FLOAT checkpoint
		state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
		with torch.no_grad():
			for model_name, model_param in self.G.named_parameters():
				if model_name in state_dict:
					model_param.copy_(state_dict[model_name].to(rank))
				elif "wav2vec2" in model_name: pass
				else:
					print(f"! Warning; {model_name} not found in state_dict.")

		del state_dict

		# 2. If a LIA checkpoint is provided, specifically overwrite the motion_AE weights
		#    This salvages checkpoints that were accidentally saved with randomly initialized motion_AEs.
		if lia_ckpt_path is not None:
			if not os.path.exists(lia_ckpt_path):
				raise FileNotFoundError(f"[ERROR] --lia_ckpt_path specified but file does not exist: {lia_ckpt_path}")

			print(f"> [Checkpoint] Overwriting motion_ae with clean LIA weights from: {lia_ckpt_path}")
			lia_state_dict = torch.load(lia_ckpt_path, map_location='cpu', weights_only=False)
			
			float_keys = [k for k in lia_state_dict.keys() if k.startswith('motion_autoencoder.')]

			try:
				if float_keys:
					# Format 1: Full FLOAT checkpoint — load all matching params
					loaded = 0
					for name, param in self.G.named_parameters():
						if name in lia_state_dict:
							param.copy_(lia_state_dict[name])
							loaded += 1
					print(f"> [Checkpoint] Format 1: Loaded {loaded} params from full FLOAT checkpoint")
				elif 'gen' in lia_state_dict:
					# Format 2: LIA training checkpoint (nested in 'gen')
					ae_state = {}
					for k, v in lia_state_dict['gen'].items():
						clean_k = k[7:] if k.startswith('module.') else k
						ae_state[clean_k] = v
					self.G.motion_autoencoder.load_state_dict(ae_state, strict=True)
					print("> [Checkpoint] Format 2: LIA Generator checkpoint loaded (strict=True — all keys matched)")
				else:
					# Format 3: Standalone export (flat dict)
					ae_state = {}
					for k, v in lia_state_dict.items():
						clean_k = k[7:] if k.startswith('module.') else k
						ae_state[clean_k] = v
					self.G.motion_autoencoder.load_state_dict(ae_state, strict=True)
					print("> [Checkpoint] Format 3: Standalone autoencoder loaded (strict=True — all keys matched)")
			except RuntimeError as e:
				print(f"\n[FATAL ERROR] Failed to load LIA checkpoint strictly. Architecture mismatch?")
				print(f"Error details: {e}\n")
				raise e
				
			del lia_state_dict

	def save_video(self, vid_target_recon: torch.Tensor, video_path: str, audio_path: str) -> str:
		os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
		with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_video:
			temp_filename = temp_video.name
			vid = vid_target_recon.permute(0, 2, 3, 1)
			vid = vid.detach().clamp(-1, 1).cpu()
			vid = ((vid + 1) / 2 * 255).type('torch.ByteTensor')
			torchvision.io.write_video(temp_filename, vid, fps=self.opt.fps)			
			if audio_path is not None:
				with open(os.devnull, 'wb') as f:
					command =  "ffmpeg -i {} -i {} -c:v copy -c:a aac {} -y".format(temp_filename, audio_path, video_path)
					subprocess.call(command, shell=True, stdout=f, stderr=f)
				if os.path.exists(video_path):
					os.remove(temp_filename)
			else:
				os.rename(temp_filename, video_path)
			return video_path

	@torch.no_grad()
	def run_inference(
		self,
		res_video_path: str,
		ref_path: str,
		audio_path: str,
		a_cfg_scale: float	= 2.0,
		r_cfg_scale: float	= 1.0,
		e_cfg_scale: float	= 1.0,
		emo: str 			= 'S2E',
		nfe: int			= 10,
		no_crop: bool 		= False,
		seed: int			= 25,
		verbose: bool 		= False
	) -> str:

		data = self.data_processor.preprocess(ref_path, audio_path, no_crop = no_crop)
		if verbose: print(f"> [Done] Preprocess.")

		# inference
		d_hat = self.G.inference(
			data 		= data,
			a_cfg_scale = a_cfg_scale,
			r_cfg_scale = r_cfg_scale,
			e_cfg_scale = e_cfg_scale,
			emo 		= emo,
			nfe			= nfe,
			seed		= seed
			)['d_hat']

		res_video_path = self.save_video(d_hat, res_video_path, audio_path)
		if verbose: print(f"> [Done] result saved at {res_video_path}")
		return res_video_path


class InferenceOptions(BaseOptions):
	def __init__(self):
		super().__init__()

	def initialize(self, parser):
		super().initialize(parser)
		parser.add_argument("--ref_path",
				default=None, type=str,help='ref')
		parser.add_argument('--audio_path',
				default=None, type=str, help='audio')
		parser.add_argument('--emo',
				default=None, type=str, help='emotion', choices=['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'])
		parser.add_argument('--no_crop',
				action = 'store_true', help = 'not using crop')
		parser.add_argument('--res_video_path',
				default=None, type=str, help='res video path')
		parser.add_argument('--ckpt_path',
				default="/home/nvadmin/workspace/taek/float-pytorch/checkpoints/float.pth", type=str,
				help='Path to inference checkpoint. MUST be the *_inference.pth variant '
				     '(flat param→tensor dict). The plain .pth training checkpoint will '
				     'silently fail to load any weights. Example: float_step0010000_inference.pth')
		parser.add_argument('--lia_ckpt_path',
				default=None, type=str,
				help='Optional: path to a LIA checkpoint to overwrite the motion autoencoder '
				     'weights after loading --ckpt_path. Use this when --ckpt_path was saved '
				     'with a randomly-initialized motion AE. Accepts three formats: '
				     '(1) *_inference.pth with motion_autoencoder.* keys, '
				     '(2) LIA training .pth with a gen key, '
				     '(3) standalone flat-dict LIA export. Format is auto-detected.')
		parser.add_argument('--res_dir',
				default="./results", type=str, help='result dir')
		return parser


if __name__ == '__main__':
	opt = InferenceOptions().parse()
	opt.rank, opt.ngpus  = 0,1
	agent = InferenceAgent(opt)
	os.makedirs(opt.res_dir, exist_ok = True)

	# -------------- input -------------
	ref_path 		= opt.ref_path
	audio_path 		= opt.audio_path
	# ----------------------------------

	if opt.res_video_path is None:
		video_name = os.path.splitext(os.path.basename(ref_path))[0]
		audio_name = os.path.splitext(os.path.basename(audio_path))[0]
		call_time = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
		res_video_path = os.path.join(opt.res_dir, "%s-%s-%s-nfe%s-seed%s-acfg%s-ecfg%s-%s.mp4" \
									% (call_time, video_name, audio_name, opt.nfe, opt.seed, opt.a_cfg_scale, opt.e_cfg_scale, opt.emo))
	else:
		res_video_path = opt.res_video_path

	agent.run_inference(
		res_video_path,
		ref_path,
		audio_path,
		a_cfg_scale = opt.a_cfg_scale,
		r_cfg_scale = opt.r_cfg_scale,
		e_cfg_scale = opt.e_cfg_scale,
		emo 		= opt.emo,
		nfe			= opt.nfe,
		no_crop 	= opt.no_crop,
		seed 		= opt.seed
		)

