#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standalone dubbed-video inference for FasterLivePortrait.

Pipeline overview:
1. Read the source video and normalize the target audio for JoyVASA.
2. Track the source face across the full clip and smooth the bbox trajectory.
3. Write a temporary face-crop video using the smoothed bbox sequence.
4. Generate audio-driven lip motion with JoyVASA and resample it to source FPS.
5. Render lip-only FasterLivePortrait face crops from the stabilized source crops.
6. Build a dynamic lower-face mask with MediaPipe FaceMesh on each generated crop.
7. Histogram-match and Poisson-blend the generated lower face back into the
   original high-resolution frame.
8. Write the silent dubbed video and mux the requested audio onto the result.
"""

import argparse
import datetime
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import ffmpeg
import mediapipe as mp
import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from skimage.exposure import match_histograms
from tqdm import tqdm

sys.path.append(".")

from src.pipelines.faster_live_portrait_pipeline import FasterLivePortraitPipeline
from src.pipelines.joyvasa_audio_to_motion_pipeline import JoyVASAAudio2MotionPipeline
from src.utils.crop import parse_bbox_from_landmark
from src.utils.utils import get_rotation_matrix


if platform.system().lower() == "windows":
    FFMPEG = "third_party/ffmpeg-7.0.1-full_build/bin/ffmpeg.exe"
else:
    FFMPEG = "ffmpeg"


LOWER_FACE_OVAL = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 379, 365,
    397, 288, 361, 323, 454,
]
LOWER_NOSE = [98, 2, 327]
OUTER_LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402,
    317, 14, 87, 178, 88, 95, 78,
]
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER_FACE_MASK_IDS = sorted(set(LOWER_FACE_OVAL + LOWER_NOSE + OUTER_LIPS + INNER_LIPS))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="High-fidelity dubbed video generation for FasterLivePortrait")
    parser.add_argument("--src_video", required=True, type=str, help="Source video path")
    parser.add_argument("--audio_path", required=True, type=str, help="Replacement audio path")
    parser.add_argument("--output_video", required=True, type=str, help="Output dubbed video path")
    parser.add_argument(
        "--cfg",
        default="configs/onnx_mp_infer.yaml",
        type=str,
        help="Inference config. MediaPipe configs are recommended for this script.",
    )
    return parser.parse_args()


def ensure_parent_dir(file_path: str) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def probe_duration(media_path: str) -> Optional[float]:
    try:
        return float(ffmpeg.probe(media_path)["format"]["duration"])
    except (ffmpeg.Error, KeyError, ValueError):
        return None


def video_has_audio(video_path: str) -> bool:
    try:
        result = ffmpeg.probe(video_path, select_streams="a")
        return len(result.get("streams", [])) > 0
    except ffmpeg.Error:
        return False


def extract_source_audio_for_reference(src_video: str, output_audio_path: str) -> Optional[str]:
    if not video_has_audio(src_video):
        return None

    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-i",
            src_video,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            output_audio_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return output_audio_path


def prepare_audio_for_joyvasa(audio_path: str, prepared_audio_path: str) -> str:
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-i",
            audio_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            prepared_audio_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return prepared_audio_path


def read_video_frames(video_path: str) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps):
        fps = 25.0

    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames found in source video: {video_path}")

    return frames, float(fps)


def detect_face_landmarks(face_mesh: mp.solutions.face_mesh.FaceMesh, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    h, w = frame_bgr.shape[:2]
    results = face_mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None

    landmarks = []
    for landmark in results.multi_face_landmarks[0].landmark:
        landmarks.append([landmark.x * w, landmark.y * h])
    return np.asarray(landmarks, dtype=np.float32)


def landmarks_to_bbox(landmarks: np.ndarray, cfg) -> np.ndarray:
    bbox = parse_bbox_from_landmark(
        landmarks,
        scale=float(cfg.crop_params.src_scale),
        vx_ratio=float(cfg.crop_params.src_vx_ratio),
        vy_ratio=float(cfg.crop_params.src_vy_ratio),
    )["bbox"]
    return np.array([bbox[0, 0], bbox[0, 1], bbox[2, 0], bbox[2, 1]], dtype=np.float32)


def interpolate_missing_track(track: np.ndarray) -> np.ndarray:
    filled = track.copy()
    frame_idx = np.arange(filled.shape[0])
    for coord_idx in range(filled.shape[1]):
        valid = np.where(~np.isnan(filled[:, coord_idx]))[0]
        if len(valid) == 0:
            raise RuntimeError("Face tracking failed for every frame.")
        filled[:, coord_idx] = np.interp(frame_idx, valid, filled[valid, coord_idx])
    return filled


def fit_bbox_to_frame(bbox: Sequence[float], frame_w: int, frame_h: int) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    box_w = max(2.0, x2 - x1)
    box_h = max(2.0, y2 - y1)

    box_w = min(box_w, float(frame_w))
    box_h = min(box_h, float(frame_h))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    x1 = np.clip(cx - box_w / 2.0, 0.0, frame_w - box_w)
    y1 = np.clip(cy - box_h / 2.0, 0.0, frame_h - box_h)
    x2 = x1 + box_w
    y2 = y1 + box_h

    x1_i = int(np.floor(x1))
    y1_i = int(np.floor(y1))
    x2_i = int(np.ceil(x2))
    y2_i = int(np.ceil(y2))

    if x2_i <= x1_i:
        x2_i = min(frame_w, x1_i + 2)
    if y2_i <= y1_i:
        y2_i = min(frame_h, y1_i + 2)

    return np.array([x1_i, y1_i, x2_i, y2_i], dtype=np.int32)


def collect_smoothed_bboxes(
    frames: Sequence[np.ndarray],
    face_mesh: mp.solutions.face_mesh.FaceMesh,
    cfg,
    smoothing_sigma: float,
) -> np.ndarray:
    raw_bboxes = np.full((len(frames), 4), np.nan, dtype=np.float32)

    for idx, frame in enumerate(tqdm(frames, desc="Tracking face")):
        landmarks = detect_face_landmarks(face_mesh, frame)
        if landmarks is None:
            continue
        raw_bboxes[idx] = landmarks_to_bbox(landmarks, cfg)

    filled_bboxes = interpolate_missing_track(raw_bboxes)

    center_x = (filled_bboxes[:, 0] + filled_bboxes[:, 2]) / 2.0
    center_y = (filled_bboxes[:, 1] + filled_bboxes[:, 3]) / 2.0
    width = filled_bboxes[:, 2] - filled_bboxes[:, 0]
    height = filled_bboxes[:, 3] - filled_bboxes[:, 1]

    smooth_center_x = gaussian_filter1d(center_x, sigma=smoothing_sigma, mode="nearest")
    smooth_center_y = gaussian_filter1d(center_y, sigma=smoothing_sigma, mode="nearest")
    smooth_width = gaussian_filter1d(width, sigma=smoothing_sigma, mode="nearest")
    smooth_height = gaussian_filter1d(height, sigma=smoothing_sigma, mode="nearest")

    smoothed = np.stack(
        [
            smooth_center_x - smooth_width / 2.0,
            smooth_center_y - smooth_height / 2.0,
            smooth_center_x + smooth_width / 2.0,
            smooth_center_y + smooth_height / 2.0,
        ],
        axis=1,
    )

    frame_h, frame_w = frames[0].shape[:2]
    return np.stack([fit_bbox_to_frame(bbox, frame_w, frame_h) for bbox in smoothed], axis=0)


def write_stabilized_face_video(
    frames: Sequence[np.ndarray],
    smoothed_bboxes: np.ndarray,
    crop_size: int,
    fps: float,
    output_path: str,
) -> str:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (crop_size, crop_size))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open temporary crop video writer: {output_path}")

    for frame, bbox in tqdm(zip(frames, smoothed_bboxes), total=len(frames), desc="Writing stabilized crops"):
        x1, y1, x2, y2 = bbox.tolist()
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            raise RuntimeError("Encountered an empty crop while building the stabilized source video.")
        crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
        writer.write(crop)

    writer.release()
    return output_path


def interpolate_sequence(values: np.ndarray, target_frames: int) -> np.ndarray:
    source_frames = values.shape[0]
    if source_frames == target_frames:
        return values.astype(np.float32, copy=False)
    if source_frames == 1:
        return np.repeat(values.astype(np.float32), target_frames, axis=0)

    src_x = np.linspace(0.0, 1.0, source_frames, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)
    flat_values = values.reshape(source_frames, -1).astype(np.float32)
    flat_out = np.empty((target_frames, flat_values.shape[1]), dtype=np.float32)

    for col in range(flat_values.shape[1]):
        flat_out[:, col] = np.interp(dst_x, src_x, flat_values[:, col])

    return flat_out.reshape((target_frames,) + values.shape[1:])


def resample_motion_sequence(motion_info: dict, target_frames: int, target_fps: float) -> dict:
    motion_frames = motion_info["motion"]
    if not motion_frames:
        raise RuntimeError("JoyVASA returned an empty motion sequence.")

    exp = interpolate_sequence(np.stack([item["exp"] for item in motion_frames], axis=0), target_frames)
    scale = interpolate_sequence(np.stack([item["scale"] for item in motion_frames], axis=0), target_frames)
    trans = interpolate_sequence(np.stack([item["t"] for item in motion_frames], axis=0), target_frames)
    pitch = interpolate_sequence(np.stack([item["pitch"] for item in motion_frames], axis=0), target_frames)
    yaw = interpolate_sequence(np.stack([item["yaw"] for item in motion_frames], axis=0), target_frames)
    roll = interpolate_sequence(np.stack([item["roll"] for item in motion_frames], axis=0), target_frames)

    rotations = get_rotation_matrix(
        pitch.reshape(target_frames),
        yaw.reshape(target_frames),
        roll.reshape(target_frames),
    ).astype(np.float32)

    resampled_motion = []
    for idx in range(target_frames):
        resampled_motion.append(
            {
                "exp": exp[idx].astype(np.float32),
                "scale": scale[idx].astype(np.float32),
                "t": trans[idx].astype(np.float32),
                "pitch": pitch[idx].astype(np.float32),
                "yaw": yaw[idx].astype(np.float32),
                "roll": roll[idx].astype(np.float32),
                "R": rotations[idx][None, ...],
            }
        )

    return {
        "n_frames": target_frames,
        "output_fps": float(target_fps),
        "motion": resampled_motion,
        "c_eyes_lst": [],
        "c_lip_lst": [],
    }


def render_generated_face_crops(
    cfg,
    stabilized_crop_video: str,
    motion_info: dict,
) -> List[np.ndarray]:
    pipe = FasterLivePortraitPipeline(cfg=cfg, is_animal=False)
    prepared = pipe.prepare_source(stabilized_crop_video, realtime=False)
    if not prepared:
        raise RuntimeError("FasterLivePortrait failed to prepare the stabilized source video.")

    max_frames = min(len(pipe.src_imgs), motion_info["n_frames"])
    generated_frames: List[np.ndarray] = []

    for frame_idx in tqdm(range(max_frames), desc="Rendering lip-only FLP frames"):
        driving_motion = [motion_info["motion"][frame_idx], None, None]
        out_crop, _ = pipe.run_with_pkl(
            driving_motion,
            pipe.src_imgs[frame_idx],
            pipe.src_infos[frame_idx],
            first_frame=frame_idx == 0,
        )
        if out_crop is None:
            raise RuntimeError(f"FasterLivePortrait returned an empty frame at index {frame_idx}.")
        generated_frames.append(cv2.cvtColor(out_crop, cv2.COLOR_RGB2BGR))

    return generated_frames


def build_dynamic_lower_face_mask(
    face_bgr: np.ndarray,
    face_mesh: mp.solutions.face_mesh.FaceMesh,
    previous_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    landmarks = detect_face_landmarks(face_mesh, face_bgr)
    if landmarks is None:
        if previous_mask is not None:
            return previous_mask
        return np.zeros(face_bgr.shape[:2], dtype=np.uint8)

    face_points = landmarks[LOWER_FACE_MASK_IDS]
    hull = cv2.convexHull(face_points.astype(np.int32))
    mask = np.zeros(face_bgr.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)

    blur_sigma = max(face_bgr.shape[0], face_bgr.shape[1]) / 18.0
    blurred_mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return blurred_mask


def histogram_match_bgr(source_bgr: np.ndarray, reference_bgr: np.ndarray) -> np.ndarray:
    matched = match_histograms(source_bgr, reference_bgr, channel_axis=-1)
    return np.clip(matched, 0, 255).astype(np.uint8)


def composite_generated_face(
    original_frame: np.ndarray,
    generated_face_bgr: np.ndarray,
    smoothed_bbox: np.ndarray,
    lower_face_mask: np.ndarray,
) -> np.ndarray:
    x1, y1, x2, y2 = smoothed_bbox.tolist()
    reference_crop = original_frame[y1:y2, x1:x2]
    if reference_crop.size == 0:
        return original_frame.copy()

    target_w = x2 - x1
    target_h = y2 - y1
    resized_generated = cv2.resize(generated_face_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    resized_mask = cv2.resize(lower_face_mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    resized_mask = np.clip(resized_mask, 0, 255).astype(np.uint8)

    if not np.any(resized_mask):
        return original_frame.copy()

    matched_generated = histogram_match_bgr(resized_generated, reference_crop)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)

    try:
        return cv2.seamlessClone(matched_generated, original_frame, resized_mask, center, cv2.NORMAL_CLONE)
    except cv2.error:
        alpha = (resized_mask.astype(np.float32) / 255.0)[..., None]
        blended = (
            matched_generated.astype(np.float32) * alpha
            + reference_crop.astype(np.float32) * (1.0 - alpha)
        )
        output = original_frame.copy()
        output[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return output


def write_video(frames: Sequence[np.ndarray], fps: float, output_path: str) -> str:
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {output_path}")

    for frame in frames:
        writer.write(frame)
    writer.release()
    return output_path


def mux_audio(video_path: str, audio_path: str, output_path: str) -> str:
    ensure_parent_dir(output_path)
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-i",
            video_path,
            "-i",
            audio_path,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            output_path,
        ],
        check=True,
    )
    return output_path


def build_inference_cfg(cfg_path: str):
    cfg = OmegaConf.load(cfg_path)
    cfg.infer_params.animation_region = "lip"
    cfg.infer_params.flag_pasteback = False
    cfg.infer_params.flag_do_crop = True
    cfg.infer_params.flag_relative_motion = True
    cfg.infer_params.flag_stitching = True
    cfg.infer_params.flag_eye_retargeting = False
    cfg.infer_params.flag_lip_retargeting = False
    cfg.infer_params.flag_crop_driving_video = False
    return cfg


def main() -> None:
    args = parse_args()
    ensure_parent_dir(args.output_video)

    cfg = build_inference_cfg(args.cfg)
    crop_size = int(cfg.crop_params.src_dsize)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S")
    print(f"[video_dubber] Reading source video: {args.src_video}")
    frames, source_fps = read_video_frames(args.src_video)
    frame_count = len(frames)
    frame_h, frame_w = frames[0].shape[:2]
    print(f"[video_dubber] Source video loaded: {frame_count} frames at {source_fps:.3f} FPS ({frame_w}x{frame_h})")

    with tempfile.TemporaryDirectory(prefix=f"video_dubber_{timestamp}_") as temp_dir:
        temp_dir_path = Path(temp_dir)
        reference_audio_path = temp_dir_path / "source_audio_reference.wav"
        prepared_audio_path = temp_dir_path / "joyvasa_input.wav"
        stabilized_crop_video = temp_dir_path / "stabilized_face.mp4"
        silent_output_video = temp_dir_path / "dubbed_silent.mp4"

        extracted_reference_audio = None
        try:
            extracted_reference_audio = extract_source_audio_for_reference(
                args.src_video,
                str(reference_audio_path),
            )
        except subprocess.CalledProcessError:
            print("[video_dubber] Warning: failed to extract the source audio reference track.")

        prepared_audio = prepare_audio_for_joyvasa(args.audio_path, str(prepared_audio_path))
        source_audio_duration = probe_duration(extracted_reference_audio) if extracted_reference_audio else None
        target_audio_duration = probe_duration(prepared_audio) or probe_duration(args.audio_path)

        if source_audio_duration is not None and target_audio_duration is not None:
            print(
                "[video_dubber] Duration check - "
                f"source audio: {source_audio_duration:.3f}s, "
                f"target audio: {target_audio_duration:.3f}s"
            )

        track_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        mask_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        smoothing_sigma = max(1.0, source_fps / 12.0)
        print(f"[video_dubber] Tracking and smoothing face boxes with sigma={smoothing_sigma:.2f}")
        smoothed_bboxes = collect_smoothed_bboxes(frames, track_mesh, cfg, smoothing_sigma)

        write_stabilized_face_video(
            frames=frames,
            smoothed_bboxes=smoothed_bboxes,
            crop_size=crop_size,
            fps=source_fps,
            output_path=str(stabilized_crop_video),
        )

        print("[video_dubber] Generating JoyVASA motion")
        joyvasa_pipe = JoyVASAAudio2MotionPipeline(
            motion_model_path=cfg.joyvasa_models.motion_model_path,
            audio_model_path=cfg.joyvasa_models.audio_model_path,
            motion_template_path=cfg.joyvasa_models.motion_template_path,
            cfg_mode=cfg.infer_params.cfg_mode,
            cfg_scale=cfg.infer_params.cfg_scale,
        )
        motion_info = joyvasa_pipe.gen_motion_sequence(prepared_audio)

        if target_audio_duration is None:
            target_audio_duration = motion_info["n_frames"] / float(motion_info["output_fps"])

        target_frame_count = min(frame_count, max(1, int(round(target_audio_duration * source_fps))))
        print(
            "[video_dubber] Resampling motion - "
            f"JoyVASA: {motion_info['n_frames']} frames @ {motion_info['output_fps']} FPS, "
            f"output: {target_frame_count} frames @ {source_fps:.3f} FPS"
        )
        resampled_motion = resample_motion_sequence(motion_info, target_frame_count, source_fps)

        generated_face_crops = render_generated_face_crops(
            cfg=cfg,
            stabilized_crop_video=str(stabilized_crop_video),
            motion_info=resampled_motion,
        )

        print("[video_dubber] Compositing generated mouth region back into the source video")
        composited_frames: List[np.ndarray] = []
        previous_mask = None
        for frame_idx in tqdm(range(target_frame_count), desc="Poisson compositing"):
            generated_crop = generated_face_crops[frame_idx]
            dynamic_mask = build_dynamic_lower_face_mask(generated_crop, mask_mesh, previous_mask)
            previous_mask = dynamic_mask.copy()
            composited_frame = composite_generated_face(
                original_frame=frames[frame_idx],
                generated_face_bgr=generated_crop,
                smoothed_bbox=smoothed_bboxes[frame_idx],
                lower_face_mask=dynamic_mask,
            )
            composited_frames.append(composited_frame)

        write_video(composited_frames, source_fps, str(silent_output_video))
        mux_audio(str(silent_output_video), args.audio_path, args.output_video)

    print(f"[video_dubber] Dubbed video written to: {args.output_video}")


if __name__ == "__main__":
    main()
