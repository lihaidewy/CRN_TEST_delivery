#!/usr/bin/env python3
"""Draw configured GT boxes and radar projections before model training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.scene_config import load_scene_config, EXCLUDED_ANNOTATION_VISIBILITY
from scripts.data.frame_selection import (
    discover_camera_frames, describe_camera_frames, select_camera_frames,
)
from scripts.data.scene_preprocess_interface import (
    _frame_name,
    _validate_annotation,
    load_radar_csv,
    radar_point_to_bev,
)


BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def make_box_corners(obj: dict) -> np.ndarray:
    length, width, height = map(float, obj['size'])
    x, y, _ = map(float, obj['translation'])
    yaw = float(obj['rotation'])
    local = np.array([
        [length / 2, width / 2, 0.0], [length / 2, -width / 2, 0.0],
        [-length / 2, -width / 2, 0.0], [-length / 2, width / 2, 0.0],
        [length / 2, width / 2, height], [length / 2, -width / 2, height],
        [-length / 2, -width / 2, height], [-length / 2, width / 2, height],
    ], dtype=np.float64)
    rotation = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return local @ rotation.T + np.array([x, y, 0.0])


def project(points_world: np.ndarray, world_to_camera: np.ndarray, intrinsic: np.ndarray):
    homogeneous = np.concatenate((points_world, np.ones((len(points_world), 1))), axis=1)
    camera = (world_to_camera @ homogeneous.T).T[:, :3]
    forward = camera[:, 2]
    valid = forward > 0.1
    pixels = np.full((len(points_world), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = intrinsic[0, 0] * camera[valid, 0] / forward[valid] + intrinsic[0, 2]
    pixels[valid, 1] = intrinsic[1, 1] * camera[valid, 1] / forward[valid] + intrinsic[1, 2]
    return pixels, valid


def draw_box(image: np.ndarray, pixels: np.ndarray, valid: np.ndarray) -> None:
    for start, end in BOX_EDGES:
        if valid[start] and valid[end] and np.isfinite(pixels[[start, end]]).all():
            cv2.line(
                image,
                tuple(np.rint(pixels[start]).astype(int)),
                tuple(np.rint(pixels[end]).astype(int)),
                (0, 0, 255), 3, cv2.LINE_AA,
            )


def select_preview_frames(
    text: str | None,
    image_dir: Path,
    annotation_dir: Path,
    image_template: str,
    annotation_template: str,
    limit: int,
    seed: int | None = None,
) -> list[int]:
    inventory = discover_camera_frames(image_dir, annotation_dir, image_template, annotation_template)
    print('[INFO] ' + describe_camera_frames(inventory))
    return select_camera_frames(inventory, text, limit, seed)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--frames', help='Comma-separated final frame IDs, e.g. 112,120,150.')
    parser.add_argument('--case-id', help='Required for multi-case configs; choose one case to preview.')
    parser.add_argument('--max-frames', type=int, default=5)
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional random seed; omit to get a different random sample on each run.')
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args(argv)
    if args.max_frames < 1:
        raise ValueError('--max-frames must be positive.')

    scene = load_scene_config(args.config)
    scene.validate_raw_inputs()
    cfg = scene.raw
    inputs = dict(cfg['inputs'])
    cases = inputs.get('cases')
    if cases is not None:
        if not args.case_id:
            raise ValueError('This config contains multiple cases; pass --case-id to preview one case.')
        matches = [case for case in cases if case['case_id'] == args.case_id]
        if len(matches) != 1:
            raise ValueError(f'Unknown case_id {args.case_id!r}; choose one of '
                             f'{[case["case_id"] for case in cases]}.')
        case = matches[0]
        inputs.update(case)
        for key in ('radar_coordinate_mode', 'radar_xy_y_positive', 'radar_columns'):
            inputs[key] = cfg['inputs'][key]
        inputs['image_filename_template'] = case.get(
            'image_filename_template', cfg['inputs']['image_filename_template'])
        inputs['annotation_filename_template'] = case.get(
            'annotation_filename_template', cfg['inputs']['annotation_filename_template'])
        inputs['frame_id_offset'] = int(case.get('frame_id_offset', cfg['inputs']['frame_id_offset']))
    radar_by_raw_frame = load_radar_csv(
        scene.resolve(inputs['radar_csv']), inputs['radar_columns'],
        inputs.get('radar_coordinate_mode', 'without_xy'),
        cfg['calibration']['radar']['signal_feature']['type'])
    frame_offset = int(inputs['frame_id_offset'])
    image_dir = scene.resolve(inputs['image_dir'])
    annotation_dir = scene.resolve(inputs['annotation_dir'])
    image_template = inputs['image_filename_template']
    annotation_template = inputs['annotation_filename_template']
    frames = select_preview_frames(
        args.frames, image_dir, annotation_dir,
        image_template, annotation_template, args.max_frames, args.seed)
    print(f'[INFO] selected preview frames ({len(frames)}): {frames}'
          + ('; explicit selection' if args.frames else
             f'; seed={args.seed}' if args.seed is not None else '; random seed'))
    output_dir = (args.out_dir.expanduser().resolve() if args.out_dir is not None
                  else scene.output_root / 'preprocess_preview')
    if cases is not None:
        output_dir = output_dir / args.case_id
    output_dir.mkdir(parents=True, exist_ok=True)

    intrinsics = cfg['calibration']['camera']['intrinsics']
    intrinsic = np.array([
        [float(intrinsics['fx']), 0.0, float(intrinsics['cx'])],
        [0.0, float(intrinsics['fy']), float(intrinsics['cy'])],
        [0.0, 0.0, 1.0],
    ])
    image_width = int(cfg['calibration']['camera']['image_width'])
    image_height = int(cfg['calibration']['camera']['image_height'])

    for frame in frames:
        raw_frame = frame - frame_offset
        image_path = image_dir / _frame_name(image_template, frame)
        annotation_path = annotation_dir / _frame_name(annotation_template, frame)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f'Cannot read image: {image_path}')
        if image.shape[:2] != (image_height, image_width):
            raise ValueError(
                f'Frame {frame}: actual image is {image.shape[1]}x{image.shape[0]}, '
                f'config declares {image_width}x{image_height}.')
        annotation = json.loads(annotation_path.read_text(encoding='utf-8'))
        _validate_annotation(annotation, cfg, frame)

        visible_radar = 0
        radar_rows = radar_by_raw_frame.get(raw_frame, [])
        if not radar_rows:
            print(f'[INFO] frame={frame}（雷达帧 {raw_frame}）无雷达记录，只绘制 GT。')
        for point_data in radar_rows:
            converted = radar_point_to_bev(point_data, cfg)
            if converted is None:
                continue
            xyz, _ = converted
            pixels, valid = project(xyz[None], scene.world_to_standard_camera, intrinsic)
            if valid[0] and 0 <= pixels[0, 0] < image_width and 0 <= pixels[0, 1] < image_height:
                cv2.circle(image, tuple(np.rint(pixels[0]).astype(int)), 8, (0, 255, 255), -1, cv2.LINE_AA)
                visible_radar += 1
        shown_objects = [obj for obj in annotation.get('objects', [])
                         if obj.get('visibility') not in EXCLUDED_ANNOTATION_VISIBILITY]
        for obj in shown_objects:
            pixels, valid = project(make_box_corners(obj), scene.world_to_standard_camera, intrinsic)
            draw_box(image, pixels, valid)

        cv2.rectangle(image, (20, 20), (950, 95), (20, 20, 20), -1)
        cv2.putText(
            image, f'{scene.scene_id} frame {frame}: GT red / radar yellow',
            (35, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            image, f'GT={len(shown_objects)}, visible radar={visible_radar}',
            (35, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (230, 230, 230), 2, cv2.LINE_AA)
        output_path = output_dir / f'frame_{frame:06d}.jpg'
        if not cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError(f'Failed to write preview image: {output_path}')
        print(f'[OK] frame={frame}; GT={len(shown_objects)}; '
              f'visible radar={visible_radar}; {output_path}')

    print(f'[DONE] projection previews: {output_dir}')


if __name__ == '__main__':
    main()
