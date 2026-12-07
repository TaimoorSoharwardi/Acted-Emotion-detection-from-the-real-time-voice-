import io
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from scipy.signal import butter, filtfilt
from scipy.special import softmax
from transformers import AutoFeatureExtractor, AutoModel

torch.set_num_threads(4)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "RealTime_SER_Model.joblib"
DEFAULT_PRETRAINED_DIR = BASE_DIR / "pretrained_models"

BACKBONE_SPECS = {
    "msp_dim": ("wav2vec2-emotion-msp-dim", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"),
    "wavlm": ("wavlm-base-plus", "microsoft/wavlm-base-plus"),
    "w2v2_er": ("wav2vec2-base-superb-er", "superb/wav2vec2-base-superb-er"),
}


def highpass_filter(y: np.ndarray, sr: int, cutoff: float = 70.0, order: int = 4) -> np.ndarray:
    """Remove low-frequency DC rumble, AC hum, and mic handling thumps."""
    nyq = 0.5 * sr
    b, a = butter(order, cutoff / nyq, btype="high", analog=False)
    return filtfilt(b, a, y).astype(np.float32)


def l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32)


class EmotionPredictor:
    """Loads RealTime_SER_Model.joblib and 3 speech foundation backbones for real-time voice inference."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        pretrained_dir: Path = DEFAULT_PRETRAINED_DIR,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {model_path}")

        self.model_path = model_path
        self.pretrained_dir = pretrained_dir
        self.package: Dict[str, Any] = joblib.load(model_path)
        self.classifier = self.package["model"]
        self.classes = list(self.package["classes"])
        self.temperature = float(self.package["temperature"])
        self.prep_cfg = self.package["preprocessing"]
        self.metrics = self.package.get("metrics", {})

        self.target_sr = int(self.prep_cfg.get("target_sr", 16000))
        self.highpass_hz = float(self.prep_cfg.get("highpass_hz", 70.0))
        self.trim_top_db = float(self.prep_cfg.get("trim_top_db", 25))
        self.max_duration_sec = float(self.prep_cfg.get("max_duration_sec", 6.0))
        self.prop_decrease = float(self.prep_cfg.get("prop_decrease", 0.80))

        self.fe_msp, self.m_msp = self._load_backbone("msp_dim")
        self.fe_wl, self.m_wl = self._load_backbone("wavlm")
        self.fe_w2, self.m_w2 = self._load_backbone("w2v2_er")
        self.adv_head = self._load_msp_adv_head()

    def _load_backbone(self, key: str):
        local_folder, hf_id = BACKBONE_SPECS[key]
        local_path = self.pretrained_dir / local_folder
        src = str(local_path) if local_path.exists() else hf_id
        local_only = local_path.exists()
        fe = AutoFeatureExtractor.from_pretrained(src, local_files_only=local_only)
        model = AutoModel.from_pretrained(src, local_files_only=local_only).eval()
        return fe, model

    def _load_msp_adv_head(self):
        sf_path = self.pretrained_dir / BACKBONE_SPECS["msp_dim"][0] / "model.safetensors"
        if sf_path.exists():
            w = load_file(str(sf_path))
            return (
                w["classifier.dense.weight"],
                w["classifier.dense.bias"],
                w["classifier.out_proj.weight"],
                w["classifier.out_proj.bias"],
            )
        return None

    def decode_audio_bytes(self, raw_bytes: bytes, filename: str = "audio.wav") -> Tuple[np.ndarray, int]:
        """Decode uploaded/recorded audio bytes into float32 waveform and sample rate."""
        try:
            y, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            return y, int(sr)
        except Exception:
            suffix = Path(filename).suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            try:
                y, sr = librosa.load(tmp_path, sr=None, mono=False)
                if y.ndim > 1:
                    y = y.T
                return y.astype(np.float32), int(sr)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def preprocess_realtime_speech(
        self, audio_array: np.ndarray, orig_sr: int
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply the exact training-matched real-voice denoising and normalization pipeline."""
        y = np.asarray(audio_array, dtype=np.float32)
        if y.ndim > 1:
            y = np.mean(y, axis=1)

        raw_duration = float(len(y) / max(orig_sr, 1))
        if len(y) < int(0.25 * orig_sr):
            raise ValueError("Recording is too short (minimum 0.25 seconds of audio required).")

        raw_rms = float(np.sqrt(np.mean(y ** 2)))
        if raw_rms < 1e-5:
            raise ValueError("Audio appears silent. Please speak closer to the microphone and try again.")

        if orig_sr != self.target_sr:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=self.target_sr)

        y = y - np.mean(y)
        if len(y) > 30:
            y = highpass_filter(y, self.target_sr, cutoff=self.highpass_hz)

        # Denoise BEFORE silence trimming so noisy mic tails trim cleanly
        y_nr = nr.reduce_noise(y=y, sr=self.target_sr, stationary=True, prop_decrease=self.prop_decrease)
        y_trim, _ = librosa.effects.trim(y_nr, top_db=self.trim_top_db)
        if len(y_trim) < int(0.35 * self.target_sr):
            y_trim = y_nr

        y_norm = librosa.util.normalize(y_trim)
        max_samples = int(self.target_sr * self.max_duration_sec)
        if len(y_norm) > max_samples:
            y_norm = y_norm[:max_samples]

        stats = {
            "original_sample_rate": int(orig_sr),
            "target_sample_rate": self.target_sr,
            "raw_duration_sec": round(raw_duration, 2),
            "processed_duration_sec": round(float(len(y_norm) / self.target_sr), 2),
            "raw_rms": round(raw_rms, 5),
            "peak_after_norm": round(float(np.max(np.abs(y_norm))), 4),
            "highpass_hz": self.highpass_hz,
            "noise_reduced": True,
        }
        return y_norm.astype(np.float32), stats

    def _pool_base_backbone(self, fe, model, y16: np.ndarray) -> np.ndarray:
        inp = fe(y16, sampling_rate=self.target_sr, return_tensors="pt", padding=True)
        hs = model(**inp, output_hidden_states=True).hidden_states
        pooled = []
        for li in (-1, -2, -4, -6):
            h = hs[li].squeeze(0)
            pooled.extend([h.mean(0), h.std(0) if h.size(0) > 1 else torch.zeros_like(h[0])])
        sm = torch.stack([h.squeeze(0) for h in hs[1:]], dim=0).mean(0)
        pooled.extend([sm.mean(0), sm.std(0) if sm.size(0) > 1 else torch.zeros_like(sm[0])])
        return torch.cat(pooled, dim=0).numpy()[None, :]

    def predict_array(self, audio_array: np.ndarray, orig_sr: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        y16, audio_stats = self.preprocess_realtime_speech(audio_array, orig_sr)

        with torch.no_grad():
            inp_m = self.fe_msp(y16, sampling_rate=self.target_sr, return_tensors="pt", padding=True)
            hs_m = self.m_msp(**inp_m, output_hidden_states=True).hidden_states
            p_m = []
            for li in (-1, -2, -4, -6, -9):
                h = hs_m[li].squeeze(0)
                p_m.extend([h.mean(0), h.std(0) if h.size(0) > 1 else torch.zeros_like(h[0])])
            v_msp = torch.cat(p_m, dim=0).numpy()[None, :]

            if self.adv_head is not None:
                dw, db, ow, ob = self.adv_head
                lm = hs_m[-1].squeeze(0).mean(0)
                v_adv = (torch.matmul(torch.tanh(torch.matmul(lm, dw.t()) + db), ow.t()) + ob).numpy()[None, :]
            else:
                v_adv = np.zeros((1, 3), dtype=np.float32)

            v_wl = self._pool_base_backbone(self.fe_wl, self.m_wl, y16)
            v_w2 = self._pool_base_backbone(self.fe_w2, self.m_w2, y16)

        feat = np.hstack([
            l2_normalize_rows(v_msp),
            l2_normalize_rows(v_wl),
            l2_normalize_rows(v_w2),
            l2_normalize_rows(v_adv),
        ])

        dec = self.classifier.decision_function(feat)[0]
        probs = softmax(dec / self.temperature)
        pred_idx = int(np.argmax(probs))
        pred_emotion = self.classes[pred_idx]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        adv_vals = v_adv[0].tolist()

        return {
            "emotion": pred_emotion,
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)},
            "dimensions": {
                "arousal": round(float(np.clip(adv_vals[0], 0.0, 1.0)), 4),
                "dominance": round(float(np.clip(adv_vals[1], 0.0, 1.0)), 4),
                "valence": round(float(np.clip(adv_vals[2], 0.0, 1.0)), 4),
            },
            "audio_stats": audio_stats,
            "latency_ms": latency_ms,
        }

    def predict_bytes(self, raw_bytes: bytes, filename: str = "audio.wav") -> Dict[str, Any]:
        y, sr = self.decode_audio_bytes(raw_bytes, filename=filename)
        return self.predict_array(y, sr)
