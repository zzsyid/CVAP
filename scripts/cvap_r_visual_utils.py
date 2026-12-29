#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


@dataclass
class Clip:
    clip_id: str
    frames: Optional[np.ndarray] = None
    audio: Optional[np.ndarray] = None
    sample_rate: Optional[int] = None
    label: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def copy(self, suffix: str = "") -> "Clip":
        return Clip(
            clip_id=f"{self.clip_id}{suffix}",
            frames=None if self.frames is None else self.frames.copy(),
            audio=None if self.audio is None else self.audio.copy(),
            sample_rate=self.sample_rate,
            label=self.label,
            meta=dict(self.meta),
        )


def read_manifest(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False).copy()
    if "clip_id" not in df.columns:
        if "id" in df.columns:
            df["clip_id"] = df["id"].astype(str)
        elif "path" in df.columns:
            df["clip_id"] = df["path"].astype(str).map(lambda x: Path(x).stem)
    if "label" not in df.columns:
        if "expected_anomaly" in df.columns:
            df["label"] = df["expected_anomaly"]
        elif "final_label" in df.columns:
            df["label"] = df["final_label"]
    if "sample_id" not in df.columns and "path" in df.columns:
        df["sample_id"] = df["path"].astype(str)
    missing = {"clip_id", "path", "label"}.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    return df.reset_index(drop=True)


def _frame_paths(path: str) -> List[str]:
    root = Path(path)
    search = root / "frames" if (root / "frames").is_dir() else root
    files = []
    for ext in IMAGE_EXTS:
        files.extend(search.glob(f"*{ext}"))
    return [str(x) for x in sorted(files)]


def load_frames_from_dir(path: str, max_frames: int, stride: int, image_size: Optional[int]) -> Optional[np.ndarray]:
    paths = _frame_paths(path)[::max(1, int(stride))]
    if max_frames is not None:
        paths = paths[:int(max_frames)]
    frames = []
    for fp in paths:
        img = Image.open(fp).convert("RGB")
        if image_size is not None:
            img = img.resize((int(image_size), int(image_size)), Image.BICUBIC)
        frames.append(np.asarray(img, dtype=np.uint8))
    return np.stack(frames, axis=0) if frames else None


def load_frames_from_video(path: str, max_frames: int, stride: int, image_size: Optional[int]) -> Optional[np.ndarray]:
    try:
        import cv2  # type: ignore
    except Exception:
        cv2 = None
    if cv2 is not None:
        cap = cv2.VideoCapture(path)
        frames = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, int(stride)) == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if image_size is not None:
                    frame = cv2.resize(frame, (int(image_size), int(image_size)))
                frames.append(frame.astype(np.uint8))
                if max_frames is not None and len(frames) >= int(max_frames):
                    break
            idx += 1
        cap.release()
        if frames:
            return np.stack(frames, axis=0)
    try:
        import imageio.v2 as imageio  # type: ignore
        reader = imageio.get_reader(path)
        frames = []
        for idx, frame in enumerate(reader):
            if idx % max(1, int(stride)) != 0:
                continue
            img = Image.fromarray(frame[:, :, :3].astype(np.uint8)).convert("RGB")
            if image_size is not None:
                img = img.resize((int(image_size), int(image_size)), Image.BICUBIC)
            frames.append(np.asarray(img, dtype=np.uint8))
            if max_frames is not None and len(frames) >= int(max_frames):
                break
        reader.close()
        return np.stack(frames, axis=0) if frames else None
    except Exception as exc:
        raise RuntimeError(f"Could not read video {path}: {exc}")


def fingerprint_suppression(clip: Clip, cutoff_ratio: float, attenuation: float) -> Clip:
    if clip.frames is None:
        raise ValueError("fingerprint_suppression requires frames")
    out = clip.copy("_fingerprint")
    frames = clip.frames.astype(np.float32) / 255.0
    t, h, w, c = frames.shape
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    cutoff = (1.0 - float(cutoff_ratio)) * np.sqrt(cy ** 2 + cx ** 2)
    mask = np.ones((h, w), dtype=np.float32)
    mask[radius >= cutoff] = float(attenuation)
    filtered = np.empty_like(frames)
    for i in range(t):
        for ch in range(c):
            spec = np.fft.fftshift(np.fft.fft2(frames[i, :, :, ch])) * mask
            filtered[i, :, :, ch] = np.real(np.fft.ifft2(np.fft.ifftshift(spec)))
    out.frames = np.clip(filtered * 255.0, 0, 255).astype(np.uint8)
    return out


def jpeg(clip: Clip, quality: int) -> Clip:
    if clip.frames is None:
        raise ValueError("jpeg requires frames")
    out = clip.copy("_jpeg")
    frames = []
    for frame in clip.frames:
        buf = BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        frames.append(np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8))
    out.frames = np.stack(frames, axis=0)
    return out


def gaussian_blur(clip: Clip, sigma: float) -> Clip:
    if clip.frames is None:
        raise ValueError("gaussian_blur requires frames")
    out = clip.copy("_blur")
    out.frames = np.stack([
        np.asarray(Image.fromarray(frame).filter(ImageFilter.GaussianBlur(radius=float(sigma))), dtype=np.uint8)
        for frame in clip.frames
    ], axis=0)
    return out


def random_gaussian_visual(clip: Clip, noise_std: float = 4.0, seed: int = 7) -> Clip:
    if clip.frames is None:
        raise ValueError("random_gaussian_visual requires frames")
    rng = np.random.default_rng(seed)
    out = clip.copy("_randgaussv")
    out.frames = np.clip(clip.frames.astype(np.float32) + rng.normal(0.0, float(noise_std), size=clip.frames.shape), 0, 255).astype(np.uint8)
    return out


def random_perturbation(clip: Clip, visual_std_uint8: float = 4.0, audio_std: float = 0.0, modality: str = "V", seed: int = 7) -> Clip:
    _ = audio_std
    if clip.frames is None:
        raise ValueError("random_perturbation requires frames")
    rng = np.random.default_rng(seed)
    out = clip.copy("_rand")
    if "V" in modality.upper():
        out.frames = np.clip(clip.frames.astype(np.float32) + rng.normal(0.0, float(visual_std_uint8), size=clip.frames.shape), 0, 255).astype(np.uint8)
    return out
