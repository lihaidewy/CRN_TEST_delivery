#!/usr/bin/env python3
"""Convert ordered prediction visualisations into MP4 videos without altering images."""

from __future__ import annotations

import re
from pathlib import Path

import cv2


# ---------------------------------------------------------------------------
# User-editable settings
# ---------------------------------------------------------------------------
# 在这里填写目标电脑上的完整路径；每个 case 自动输出一个视频。
INPUT_DIR = Path(__file__).resolve().parents[2] / "outputs/evaluation/test_run1/visualizations"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs/evaluation/test_run1/videos"
FPS = 10
# 默认保留全部已有图片；不填补缺帧，视频时长为输出帧数 / FPS。
FRAME_STRIDE = 1
OUTPUT_SIZE = (1920, 1080)  # (width, height); use None to retain source resolution.
OVERWRITE = False
# ---------------------------------------------------------------------------

FRAME_PATTERN = re.compile(
    r"^(?:(?P<case_id>.+)_)?frame_(?P<frame>-?\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE)


def collect_frames(input_dir: Path) -> dict[str | None, list[tuple[int, Path]]]:
    """Group by case first; repeated numeric frames in different cases are valid."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    groups = {}
    seen = set()
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        match = FRAME_PATTERN.match(path.name)
        if match:
            case_id, frame = match.group('case_id'), int(match.group('frame'))
            key = (case_id, frame)
            if key in seen:
                raise ValueError(f"Duplicate frame for case={case_id!r}: {frame}")
            seen.add(key)
            groups.setdefault(case_id, []).append((frame, path))
    return {case_id: sorted(frames, key=lambda item: item[0])
            for case_id, frames in groups.items()}


def convert(frames: list[tuple[int, Path]], output_video: Path) -> None:
    """Encode one case only; input frames are already numerically sorted."""
    if output_video.exists() and not OVERWRITE:
        raise FileExistsError(
            f"Output already exists: {output_video}\n"
            "Set OVERWRITE = True in this script to replace it."
        )

    if not frames:
        raise RuntimeError("No frames to encode.")
    total_input_frames = len(frames)
    frames = frames[::FRAME_STRIDE]

    first = cv2.imread(str(frames[0][1]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Cannot read the first image: {frames[0][1]}")
    source_height, source_width = first.shape[:2]
    width, height = OUTPUT_SIZE if OUTPUT_SIZE is not None else (source_width, source_height)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    # mp4v is widely available through OpenCV and produces an MP4 readable by
    # PowerPoint and ordinary desktop players without requiring an ffmpeg CLI.
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("Cannot open the MP4 writer. Check OpenCV codec support.")

    try:
        expected_index = frames[0][0]
        for position, (frame_index, image_path) in enumerate(frames, start=1):
            if frame_index != expected_index:
                print(f"[warning] Frame index jump: expected {expected_index}, got {frame_index}")
            expected_index = frame_index + FRAME_STRIDE
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Cannot read image: {image_path}")
            if image.shape[:2] != (source_height, source_width):
                raise ValueError(
                    f"Image size mismatch at {image_path}: {image.shape[1]}x{image.shape[0]}, "
                    f"expected {source_width}x{source_height}."
                )
            if (source_width, source_height) != (width, height):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(image)
            if position % 50 == 0 or position == len(frames):
                print(f"written {position}/{len(frames)} frames")
    finally:
        writer.release()

    duration = len(frames) / FPS
    print(f"[OK] video: {output_video}")
    print(f"input_frames={total_input_frames}, written_frames={len(frames)}, stride={FRAME_STRIDE}")
    print(f"fps={FPS}, size={width}x{height}, duration={duration:.1f}s")


def main() -> None:
    if FPS <= 0:
        raise ValueError("FPS must be positive.")
    if FRAME_STRIDE <= 0:
        raise ValueError("FRAME_STRIDE must be positive.")
    groups = collect_frames(INPUT_DIR)
    if not groups:
        raise RuntimeError(f"No case_id_frame_<number> or frame_<number> images found in {INPUT_DIR}")
    jobs = [(case_id, frames, OUTPUT_DIR / f"{case_id if case_id is not None else 'frames'}.mp4")
            for case_id, frames in groups.items()]
    if len({path for _, _, path in jobs}) != len(jobs):
        raise ValueError("Case names and legacy frame names produce conflicting video filenames.")
    # Check every output before encoding the first case.
    for _, _, path in jobs:
        if path.exists() and not OVERWRITE:
            raise FileExistsError(f"Output already exists: {path}; use a new OUTPUT_DIR.")
    for case_id, frames, output_video in jobs:
        print(f"\n[video] case={case_id!r} | {INPUT_DIR} -> {output_video}")
        convert(frames, output_video)


if __name__ == "__main__":
    main()
