import glob
import os
import shutil
import subprocess
import tempfile
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

from .clip import Clip


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
AUDIO_NAMES = ("audio.wav", "audio.flac", "audio.ogg")


def read_manifest(
    path: str,
    max_clips: Optional[int] = None,
    path_map: Optional[List[Dict[str, str]]] = None,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = normalize_manifest_columns(df)
    if path_map:
        df["path"] = df["path"].map(lambda p: apply_path_map(str(p), path_map))
    required = {"clip_id", "path", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError("Manifest missing required columns: %s" % sorted(missing))
    df = df.reset_index(drop=True).copy()
    if "sample_id" not in df.columns:
        path_series = df["path"].astype(str)
        df["sample_id"] = path_series.where(
            df["path"].notna(),
            df["clip_id"].astype(str) + "#" + df.index.astype(str),
        )
    df["sample_id"] = df["sample_id"].astype(str)
    if max_clips is not None:
        df = df.head(int(max_clips)).copy()
    return df


def normalize_manifest_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common project/legacy manifest schemas.

    Supported schemas include:
    - this MVP: clip_id, path, label
    - legacy: id, path, expected_anomaly
    - AVH-style: path, label
    """

    out = df.copy()
    if "clip_id" not in out.columns:
        if "id" in out.columns:
            out["clip_id"] = out["id"].astype(str)
        elif "source_id" in out.columns:
            out["clip_id"] = out["source_id"].astype(str)
        elif "path" in out.columns:
            out["clip_id"] = out["path"].astype(str).map(
                lambda p: os.path.splitext(os.path.basename(p))[0]
            )
    if "label" not in out.columns:
        if "expected_anomaly" in out.columns:
            out["label"] = out["expected_anomaly"]
        elif "final_label" in out.columns:
            out["label"] = out["final_label"]
    if "fake_type" not in out.columns:
        if "type" in out.columns:
            out["fake_type"] = out["type"]
        elif "perturbation" in out.columns:
            out["fake_type"] = out["perturbation"]
    return out


def apply_path_map(path: str, path_map: List[Dict[str, str]]) -> str:
    normalized = path.replace("\\", "/")
    for rule in path_map:
        src = str(rule.get("from", "")).replace("\\", "/").rstrip("/")
        dst = str(rule.get("to", "")).replace("\\", "/").rstrip("/")
        if src and normalized.startswith(src):
            return dst + normalized[len(src) :]
    return path


def list_frame_paths(path: str) -> List[str]:
    frame_dir = os.path.join(path, "frames")
    search_dir = frame_dir if os.path.isdir(frame_dir) else path
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(os.path.join(search_dir, "*" + ext)))
    return sorted(files)


def find_audio_path(path: str) -> Optional[str]:
    for name in AUDIO_NAMES:
        candidate = os.path.join(path, name)
        if os.path.isfile(candidate):
            return candidate
    audio_dir = os.path.join(path, "audio")
    if os.path.isdir(audio_dir):
        for ext in (".wav", ".flac", ".ogg"):
            matches = glob.glob(os.path.join(audio_dir, "*" + ext))
            if matches:
                return sorted(matches)[0]
    return None


def load_frames_from_dir(
    path: str,
    max_frames: Optional[int] = 32,
    stride: int = 1,
    image_size: Optional[int] = None,
) -> Optional[np.ndarray]:
    frame_paths = list_frame_paths(path)
    if not frame_paths:
        return None
    frame_paths = frame_paths[:: max(1, int(stride))]
    if max_frames is not None:
        frame_paths = frame_paths[: int(max_frames)]

    frames = []
    for fp in frame_paths:
        img = Image.open(fp).convert("RGB")
        if image_size is not None:
            img = img.resize((int(image_size), int(image_size)), Image.BICUBIC)
        frames.append(np.asarray(img, dtype=np.uint8))
    if not frames:
        return None
    return np.stack(frames, axis=0)


def load_frames_from_video(
    path: str,
    max_frames: Optional[int] = 32,
    stride: int = 1,
    image_size: Optional[int] = None,
) -> Optional[np.ndarray]:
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
        if frames:
            return np.stack(frames, axis=0)
    except Exception as exc:
        raise RuntimeError(
            "Could not read video file '%s'. Install opencv-python or use an "
            "extracted frame directory. Original error: %s" % (path, exc)
        )
    return None


def load_audio(path: str) -> (Optional[np.ndarray], Optional[int]):
    if os.path.isdir(path):
        audio_path = find_audio_path(path)
    else:
        audio_path = None
    if audio_path is None:
        return None, None
    audio, sr = sf.read(audio_path, always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    return audio, int(sr)


def _resolve_ffmpeg_exe() -> Optional[str]:
    """Find an ffmpeg executable if one is available."""

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        return ffmpeg_exe

    env_ffmpeg = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if env_ffmpeg and os.path.isfile(env_ffmpeg):
        return env_ffmpeg

    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def load_audio_from_video(path: str) -> (Optional[np.ndarray], Optional[int]):
    """Extract audio from a video file.

    Fallback order:
    1. `ffmpeg` from PATH
    2. `IMAGEIO_FFMPEG_EXE`
    3. `imageio_ffmpeg`
    4. `moviepy`
    """

    ffmpeg_exe = _resolve_ffmpeg_exe()
    if ffmpeg_exe:
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    path,
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    wav_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            audio, sr = sf.read(wav_path, always_2d=False)
            audio = np.asarray(audio, dtype=np.float32)
            return audio, int(sr)
        except Exception:
            pass
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    try:
        from moviepy.editor import VideoFileClip  # type: ignore

        clip = VideoFileClip(path)
        if clip.audio is None:
            clip.close()
            return None, None
        audio = clip.audio.to_soundarray(fps=clip.audio.fps)
        sr = int(clip.audio.fps)
        clip.close()
        return np.asarray(audio, dtype=np.float32), sr
    except Exception:
        return None, None


def load_clip(
    row: Dict,
    max_frames: Optional[int] = 32,
    frame_stride: int = 1,
    image_size: Optional[int] = None,
) -> Clip:
    path = str(row["path"])
    if os.path.isdir(path):
        frames = load_frames_from_dir(path, max_frames, frame_stride, image_size)
        audio, sr = load_audio(path)
    elif os.path.isfile(path) and path.lower().endswith(VIDEO_EXTS):
        frames = load_frames_from_video(path, max_frames, frame_stride, image_size)
        audio, sr = load_audio_from_video(path)
    else:
        raise FileNotFoundError("Unsupported clip path: %s" % path)

    meta = {k: row[k] for k in row.keys() if k not in {"clip_id", "path", "label"}}
    meta["path"] = path
    meta["sample_id"] = str(row.get("sample_id", path))
    return Clip(
        clip_id=str(row["clip_id"]),
        frames=frames,
        audio=audio,
        sample_rate=sr,
        label=int(row["label"]),
        meta=meta,
    )


def save_clip_frames(clip: Clip, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    if clip.frames is not None:
        frame_dir = os.path.join(out_dir, "frames")
        os.makedirs(frame_dir, exist_ok=True)
        for i, frame in enumerate(clip.frames):
            Image.fromarray(frame.astype(np.uint8)).save(
                os.path.join(frame_dir, "%06d.png" % i)
            )
    if clip.audio is not None and clip.sample_rate is not None:
        sf.write(os.path.join(out_dir, "audio.wav"), clip.audio, clip.sample_rate)
