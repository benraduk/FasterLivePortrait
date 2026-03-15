# Dubbing Pipeline

This repository now includes a standalone script, `video_dubber.py`, for high-fidelity video dubbing with FasterLivePortrait.

The goal of this pipeline is different from the repo's default paste-back flow:

- Use JoyVASA audio-driven generation to animate only the mouth and jaw.
- Preserve the original source video's head pose, eye blinks, and most natural facial motion.
- Replace the lower face with a dynamically masked, color-matched, Poisson-blended result for a more seamless high-resolution composite.

## What Was Added

- New standalone script: `video_dubber.py`
- New dependency declaration: `scipy`
  - added to `requirements.txt`
  - added to `requirements_macos.txt`
  - added to `requirements_win.txt`

## Why This Script Exists

The built-in FasterLivePortrait audio path already supports JoyVASA, but its default output path is aimed at standard generation and repo-level paste-back.

For dubbing, the main quality risks are:

- frame-to-frame face crop jitter
- using a static mask that does not follow the lower face well
- color and lighting mismatches between generated crops and the original footage
- visible seams when pasting the generated mouth region back into a high-resolution source frame

`video_dubber.py` addresses those issues with a custom tracking and compositing pipeline around the existing FasterLivePortrait and JoyVASA internals.

## High-Level Pipeline

The script performs these stages:

1. Read the source video and replacement audio.
2. Optionally extract the source video's original audio for duration comparison.
3. Track the face across the entire source video with MediaPipe FaceMesh.
4. Convert the detected landmarks into face bounding boxes.
5. Smooth the bbox trajectory over time with a 1D Gaussian filter.
6. Crop the source video using the smoothed bboxes to create a stabilized face-only driving source.
7. Run JoyVASA on the replacement audio to produce LivePortrait-compatible motion.
8. Resample the generated motion sequence to the source video's FPS.
9. Run FasterLivePortrait in lip-only mode so only the mouth/jaw region is animated.
10. Run MediaPipe FaceMesh on the generated face crops.
11. Build a dynamic lower-face convex-hull mask from jaw, lower cheek, nose-base, and lip landmarks.
12. Apply heavy Gaussian blur to the mask to create a soft alpha region.
13. Resize the generated crop back to the smoothed bbox in the original frame.
14. Histogram-match the generated crop to the original face crop.
15. Blend the result back into the original frame with `cv2.seamlessClone`.
16. Write the final silent video and mux the replacement audio onto it with `ffmpeg`.

## How The Script Uses Existing FasterLivePortrait Code

The script intentionally reuses the repo's proven model paths instead of re-implementing generation.

It uses:

- `JoyVASAAudio2MotionPipeline`
  - generates motion from audio
- `FasterLivePortraitPipeline`
  - renders the animated face crops
- `parse_bbox_from_landmark`
  - converts MediaPipe landmarks into a stable face region suitable for source cropping

The script forces FasterLivePortrait into lip-only animation mode by overriding:

- `animation_region = "lip"`

That means the generated motion is isolated to the mouth-related expression channels instead of reanimating the whole face and pose.

## Important Design Choices

### 1. Smoothed Bounding Boxes

Raw per-frame face detections are noisy. Even small bbox changes create visible jitter when the source face is cropped frame-by-frame.

To reduce that, the script:

- detects the face across the full clip first
- interpolates over frames where detection is missing
- smooths center-x, center-y, width, and height independently with `scipy.ndimage.gaussian_filter1d`

This produces a much more stable source crop sequence for FLP inference.

### 2. Motion Resampling

JoyVASA outputs motion at its own internal FPS. The source video may use a different FPS.

If those are not aligned, lip motion can drift or feel temporally inconsistent. The script therefore:

- generates the full JoyVASA motion sequence
- linearly interpolates expression, translation, scale, and Euler angles
- rebuilds the rotation matrices
- matches the motion timeline to the source-video FPS

### 3. Dynamic Lower-Face Mask

Instead of a static ellipse or rectangle mask, the script builds a mask from MediaPipe facial landmarks for each generated frame.

The mask includes:

- jawline
- lower cheeks
- lower nose
- outer lips
- inner lips

Those points are wrapped with `cv2.convexHull`, then heavily feathered with `cv2.GaussianBlur`.

This gives a softer and more adaptive blend region around the mouth and chin.

### 4. Histogram Matching Before Blending

Generated crops often differ slightly in brightness, tone, or color temperature from the original source frame.

Before blending, the script applies histogram matching with `skimage.exposure.match_histograms` so the generated face crop better matches the original crop's color distribution.

### 5. Poisson Blending

The final paste-back uses:

- `cv2.seamlessClone`

This helps hide the seam between the generated lower face and the original frame by blending gradients rather than just alpha-compositing pixels directly.

If OpenCV Poisson blending fails for any reason, the script falls back to soft alpha blending using the blurred mask.

## Files Changed

- `video_dubber.py`
- `requirements.txt`
- `requirements_macos.txt`
- `requirements_win.txt`

## Local Requirements

You need the normal FasterLivePortrait dependencies plus:

- `ffmpeg` available on your system path
- the FasterLivePortrait checkpoints already downloaded
- the JoyVASA checkpoints already downloaded
- `scipy`

The script defaults to:

- `configs/onnx_mp_infer.yaml`

That config is a good default because it already uses MediaPipe for face analysis, which aligns well with the custom tracking and mask generation in this pipeline.

## Model Checkpoints

Make sure the following model assets are present, matching the paths in your config:

- LivePortrait ONNX or TRT models
- JoyVASA motion generator
- JoyVASA motion template
- Chinese Hubert audio model

The relevant config keys are:

- `joyvasa_models.motion_model_path`
- `joyvasa_models.audio_model_path`
- `joyvasa_models.motion_template_path`

If you already followed the repo's JoyVASA setup instructions, you should be close to ready.

## Installation

Use the repo's usual environment setup, then install dependencies.

Example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, if you normally use the macOS-specific dependency file:

```bash
pip install -r requirements_macos.txt
```

On Windows:

```bash
pip install -r requirements_win.txt
```

Also make sure `ffmpeg` is installed and available from the command line:

```bash
ffmpeg -version
```

## How To Run

Run the new standalone script from the repository root:

```bash
python video_dubber.py \
  --src_video path/to/source.mp4 \
  --audio_path path/to/new_audio.wav \
  --output_video path/to/dubbed.mp4
```

### Arguments

- `--src_video`
  - path to the original source video
- `--audio_path`
  - path to the replacement audio track
- `--output_video`
  - path to the final dubbed output video
- `--cfg`
  - optional config path
  - defaults to `configs/onnx_mp_infer.yaml`

Example with an explicit config:

```bash
python video_dubber.py \
  --src_video assets/examples/driving/d13.mp4 \
  --audio_path assets/examples/driving/a-01.wav \
  --output_video results/dubbed-d13.mp4 \
  --cfg configs/onnx_mp_infer.yaml
```

## What Happens During Execution

When you run the script, it will:

- load all source frames into memory
- track and smooth the face bounding boxes
- create a temporary stabilized face-crop video
- convert the target audio to mono 16 kHz WAV for JoyVASA
- generate the audio-driven motion sequence
- resample that motion sequence to match the source timeline
- render FLP lip-only crops
- build a dynamic mask for each generated frame
- histogram-match and Poisson-blend the generated mouth region back into the original source frames
- write a temporary silent video
- mux your replacement audio into the final output file

Temporary files are created in a temporary directory and are cleaned up automatically when the script finishes.

## Output Behavior

The final output video:

- keeps the original source resolution
- keeps the original head pose and non-mouth motion from the source clip as much as possible
- applies only audio-driven lip/jaw motion from JoyVASA
- uses the replacement audio as the final audio track
- is trimmed with `-shortest` during muxing so the output does not exceed the shorter of the video or replacement audio

## Practical Tips

- Use clean, front-facing or near-front-facing footage for best results.
- Clips with only one clearly visible face work best.
- Extreme occlusions, fast motion, profile views, or frequent hand-to-face contact can degrade tracking and compositing quality.
- If the replacement audio is much longer than the source video, the output is capped by the source video length.
- If the replacement audio is shorter than the source video, the final muxed output stops at the shorter stream.

## Performance Notes

The script currently:

- loads the full source video into memory
- runs MediaPipe tracking across the full clip before generation
- performs per-frame compositing on the CPU

That is fine for moderate-length clips, but long videos may need more memory and time.

If you want to optimize later, natural improvements would be:

- stream frames instead of loading the full clip
- cache landmarks if you want debugging or reuse
- add chunked processing for longer videos
- expose smoothing and mask parameters as CLI flags

## Troubleshooting

### No face detected

Possible causes:

- the face is too small
- the face is heavily occluded
- the clip contains large pose changes

Try:

- using a clip with a larger, clearer face
- trimming the video to the visible speaking region
- switching to a different config if your local setup uses TRT rather than ONNX

### `ffmpeg` not found

Install `ffmpeg` and confirm:

```bash
ffmpeg -version
```

### Missing JoyVASA or LivePortrait checkpoints

Confirm the paths in your selected config file exist locally.

### Output lips look temporally off

This can happen if:

- the replacement audio is very different from the source pacing
- the clip has difficult tracking
- the crop region is too unstable due to unusual framing

The current script already resamples motion to source FPS, which helps significantly, but very difficult source footage can still produce artifacts.

## Validation Performed

The implementation was validated with:

- Python syntax compilation of `video_dubber.py`
- lint check on the new script and touched files

A full end-to-end dubbing run was not executed during implementation because no concrete local source-video and audio pair were provided in the task itself.

## Summary

`video_dubber.py` is a custom dubbing-oriented pipeline built on top of FasterLivePortrait and JoyVASA.

It adds:

- temporally smoothed face tracking
- lip-only motion isolation
- dynamic landmark-based lower-face masking
- histogram matching
- Poisson blending

The result is a more robust, more production-oriented paste-back workflow for replacing mouth motion in a real source video while keeping the rest of the original performance intact.
