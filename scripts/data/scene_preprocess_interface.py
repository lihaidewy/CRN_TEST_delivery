#!/usr/bin/env python3
"""Config-driven preparation of one static roadside camera-radar scene.

Read an existing scene JSON and prepare model data. No interactive setup,
installation, preview, training or evaluation is started by this program.
``validate`` and ``prepare --dry-run`` are optional read-only checks.

It is intended for tabular radar data and one S3-style JSON annotation per
frame. The scene JSON selects either polar range/azimuth input or Cartesian
radar-local x/y input. CSV columns and radar installation parameters are
declared in the scene JSON; speed must be radial Doppler speed.

Examples:
  python scripts/data/scene_preprocess_interface.py validate \
      --config configs/my_real_scene.json
  python scripts/data/scene_preprocess_interface.py prepare \
      --config configs/my_real_scene.json --image-mode symlink

``prepare`` is independent from the legacy S1/S2/S3 scripts and never edits
their files.  The dynamic training experiment reads the same JSON, so its
spatial geometry cannot silently diverge from preprocessing.
"""

from __future__ import annotations

import argparse
import csv
import filecmp
import json
import os
import pickle
import shutil
import sys
import tempfile
import copy
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2
from pyquaternion import Quaternion


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.scene_config import (
    AXIS_FORWARD_LEFT_UP_TO_RIGHT_DOWN_FORWARD,
    ANNOTATION_VISIBILITY_VALUES,
    EXCLUDED_ANNOTATION_VISIBILITY,
    load_scene_config,
    radar_signal_config_fingerprint,
)
from scripts.data.radar_csv_utils import detect_csv_dialect, resolve_csv_columns
from scripts.data.frame_selection import (
    FRAME_SELECTION_POLICY, discover_camera_frames, describe_camera_frames,
)


def load_config(path: Path) -> tuple[dict, Path]:
    scene = load_scene_config(path)
    scene.validate_raw_inputs()
    return scene.raw, scene.base_dir


def _config_path(config_dir: Path, text: str) -> Path:
    path = Path(text).expanduser()
    return path if path.is_absolute() else (config_dir / path).resolve()


def _frame_name(template: str, frame: int) -> str:
    try:
        return template.format(frame=frame)
    except Exception as error:
        raise ValueError(f'Invalid filename template {template!r}; use e.g. {{frame}}.png.') from error


def chronological_split(raw_frames: list[int], config: dict) -> tuple[dict[int, str], dict[str, int]]:
    """Split sorted valid frames into contiguous train/val/test blocks."""
    split = config['dataset_split']
    if split['strategy'] == 'none':
        return {frame: 'train' for frame in raw_frames}, {
            'train': len(raw_frames), 'val': 0, 'test': 0,
        }
    total = len(raw_frames)
    if split['strategy'] == 'within_case_chronological':
        if total < 2:
            raise ValueError(
                'Each case needs at least two valid frames for a within-case train/test split.')
        n_train = round(total * float(split['train_ratio']))
        n_train = min(max(n_train, 1), total - 1)
        names = ['train'] * n_train + ['test'] * (total - n_train)
        return dict(zip(raw_frames, names)), {
            'train': n_train, 'val': 0, 'test': total - n_train,
        }
    if total < 3:
        raise ValueError('Chronological train/val/test splitting requires at least three valid frames.')
    n_train = round(total * float(split['train_ratio']))
    n_test = round(total * float(split['test_ratio']))
    n_val = total - n_train - n_test
    if min(n_train, n_val, n_test) < 1:
        raise ValueError(
            f'Split produced train/val/test={n_train}/{n_val}/{n_test}; provide more frames.')
    names = ['train'] * n_train + ['val'] * n_val + ['test'] * n_test
    return dict(zip(raw_frames, names)), {
        'train': n_train, 'val': n_val, 'test': n_test,
    }


def load_radar_csv(
        path: Path, columns: dict[str, str], coordinate_mode: str = 'without_xy',
        signal_feature_type: str = 'snr'
) -> dict[int, list[dict[str, float]]]:
    grouped: dict[int, list[dict[str, float]]] = defaultdict(list)
    if coordinate_mode not in ('with_xy', 'without_xy'):
        raise ValueError('radar_coordinate_mode must be `with_xy` or `without_xy`.')
    coordinate_keys = ('x', 'y') if coordinate_mode == 'with_xy' else ('range', 'azimuth')
    if signal_feature_type not in ('none', 'rcs', 'snr'):
        raise ValueError('signal_feature_type must be `none`, `rcs`, or `snr`.')
    required_keys = ['frame', 'radial_speed', *coordinate_keys]
    if signal_feature_type != 'none':
        required_keys.append('snr')
    missing_keys = [key for key in required_keys if key not in columns or not str(columns[key])]
    if missing_keys:
        raise ValueError(f'radar_columns missing required keys for {coordinate_mode}: {missing_keys}.')
    with path.open(newline='', encoding='utf-8-sig') as handle:
        sample = handle.read(65536)
        dialect = detect_csv_dialect(sample)
        handle.seek(0)
        reader = csv.DictReader(handle, dialect=dialect)
        if reader.fieldnames is None:
            raise ValueError(f'{path} has no CSV header.')
        try:
            actual_columns = resolve_csv_columns(reader.fieldnames, columns, required_keys)
        except ValueError as exc:
            raise ValueError(f'{path}: {exc}') from exc
        for point_id, row in enumerate(reader):
            values = {'radial_speed_mps': float(row[actual_columns['radial_speed']])}
            # Keep the historical 7-channel radar tensor intact while ensuring
            # no signal-strength information enters the model in `none` mode.
            values['snr'] = (0.0 if signal_feature_type == 'none'
                             else float(row[actual_columns['snr']]))
            if coordinate_mode == 'with_xy':
                values.update(x_m=float(row[actual_columns['x']]),
                              y_m=float(row[actual_columns['y']]))
            else:
                values.update(range_m=float(row[actual_columns['range']]),
                              angle=float(row[actual_columns['azimuth']]))
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError(f'{path}: row {point_id + 2} contains NaN or infinity.')
            grouped[int(row[actual_columns['frame']])].append({
                **values,
                'point_id': point_id,
            })
    return grouped


def normalized_world_to_standard_camera(config: dict) -> np.ndarray:
    """Return normalized-BEV-world -> CRN-standard-camera transform."""
    calibration = config['calibration']
    raw_world_to_camera = np.asarray(
        calibration['camera']['world_to_camera_4x4'], dtype=np.float64)
    normalized_to_raw = np.eye(4, dtype=np.float64)
    normalized_to_raw[2, 3] = float(calibration['ground_z_world_m'])
    if calibration['coordinate_convention'] == 'world_forward_left_up__camera_forward_left_up':
        # S3-style JSON camera coordinate is [forward, left, up].
        return AXIS_FORWARD_LEFT_UP_TO_RIGHT_DOWN_FORWARD @ raw_world_to_camera @ normalized_to_raw
    # S1/S2 effective calibration is already CRN-standard [right, down,
    # forward], so an extra axis conversion here would be a coordinate error.
    return raw_world_to_camera @ normalized_to_raw


def radar_point_to_bev(point: dict[str, float], config: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert configured polar or radar-local Cartesian coordinates to BEV.

    Polar slant range uses the configured return-plane height as an elevation
    approximation. Cartesian x/y are already horizontal coordinates; both
    paths then apply the configured radar yaw and world-plane position.
    """
    radar = config['calibration']['radar']
    inputs = config['inputs']
    coordinate_mode = inputs.get('radar_coordinate_mode', 'without_xy')
    if coordinate_mode == 'with_xy':
        local_x, local_y = point['x_m'], point['y_m']
        if inputs.get('radar_xy_y_positive', 'left') == 'right':
            local_y = -local_y
        angle = np.arctan2(local_y, local_x)
    else:
        vertical_delta = (float(radar['height_above_ground_m'])
                          - float(radar.get('return_height_above_ground_m', 0.0)))
        measured_range = point['range_m']
        if radar['range_type'] == 'slant':
            horizontal_sq = measured_range ** 2 - vertical_delta ** 2
            if horizontal_sq <= 0.1:
                return None
            horizontal_range = np.sqrt(horizontal_sq)
        else:
            horizontal_range = measured_range
        angle = point['angle']
        if radar['angle_unit'] == 'degree':
            angle = np.deg2rad(angle)
        if radar['angle_positive'] == 'right':
            angle = -angle
        local_x = horizontal_range * np.cos(angle)
        local_y = horizontal_range * np.sin(angle)
    yaw = np.deg2rad(float(radar['yaw_deg']))
    x = local_x * np.cos(yaw) - local_y * np.sin(yaw) + float(radar['position_world_xy_m'][0])
    y = local_x * np.sin(yaw) + local_y * np.cos(yaw) + float(radar['position_world_xy_m'][1])
    # Doppler is radial speed, not the physical vehicle vx/vy.  These remain
    # directional radar features for model compatibility.
    radial_vx = point['radial_speed_mps'] * np.cos(angle + yaw)
    radial_vy = point['radial_speed_mps'] * np.sin(angle + yaw)
    return (np.array([x, y, float(radar.get('return_height_above_ground_m', 0.0))], dtype=np.float32),
            np.array([radial_vx, radial_vy], dtype=np.float32))


def _link_or_copy(source: Path, destination: Path, mode: str) -> None:
    if destination.exists() or destination.is_symlink():
        if destination.resolve() == source.resolve():
            return
        if mode == 'copy':
            shutil.copy2(source, destination)
            return
        if mode == 'none' and destination.is_file():
            return
        raise FileExistsError(f'Output image already exists and differs: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'symlink':
        destination.symlink_to(source.resolve())
    elif mode == 'copy':
        shutil.copy2(source, destination)
    elif mode == 'none':
        raise FileNotFoundError(f'--image-mode none requires existing image: {destination}')
    else:
        raise ValueError(f'Unknown image mode {mode!r}.')


def _validate_annotation(annotation: dict, config: dict, frame: int) -> None:
    objects = annotation.get('objects', [])
    if not isinstance(objects, list):
        raise ValueError(f'Frame {frame}: annotation objects must be a list.')
    for object_index, obj in enumerate(objects):
        context = f'Frame {frame}, object {object_index}'
        visibility = obj.get('visibility')
        if (visibility is not None and
                (not isinstance(visibility, str) or
                 visibility not in ANNOTATION_VISIBILITY_VALUES)):
            raise ValueError(
                f'{context}: visibility must be `full`, `partial`, or `none`; got {visibility!r}.')
        for key, length in (('translation', 3), ('size', 3)):
            value = obj.get(key)
            if not isinstance(value, (list, tuple)) or len(value) != length:
                raise ValueError(f'{context}: {key} must contain {length} numbers.')
            if not np.isfinite(np.asarray(value, dtype=np.float64)).all():
                raise ValueError(f'{context}: {key} contains a non-finite number.')
        if any(float(value) <= 0 for value in obj['size']):
            raise ValueError(f'{context}: length, width and height must all be positive.')
        if not np.isfinite(float(obj.get('rotation', np.nan))):
            raise ValueError(f'{context}: rotation must be a finite yaw in radians.')

    camera = config['calibration']['camera']
    if 'intrinsics' in annotation:
        for key in ('fx', 'fy', 'cx', 'cy'):
            if not np.isclose(
                    float(annotation['intrinsics'][key]), float(camera['intrinsics'][key]),
                    rtol=0.0, atol=1e-5):
                raise ValueError(
                    f'Frame {frame}: annotation intrinsics.{key} differs from the scene config. '
                    'Do not mix images from a different crop/zoom/calibration.')
    if 'extrinsics_matrix_4x4' in annotation:
        if not np.allclose(
                np.asarray(annotation['extrinsics_matrix_4x4'], dtype=np.float64),
                np.asarray(camera['world_to_camera_4x4'], dtype=np.float64), atol=1e-6):
            raise ValueError(
                f'Frame {frame}: annotation extrinsics differ from the static scene config.')


def _visibility_counts(annotation: dict, config: dict) -> dict[str, int]:
    counts = {'full': 0, 'partial': 0, 'none': 0, 'missing': 0}
    for obj in annotation.get('objects', []):
        visibility = obj.get('visibility')
        key = visibility if visibility is not None else 'missing'
        counts[key] += 1
    excluded_values = set(EXCLUDED_ANNOTATION_VISIBILITY)
    counts['excluded'] = sum(counts.get(value, 0) for value in excluded_values)
    counts['kept'] = sum(counts[key] for key in ('full', 'partial', 'none', 'missing')) - counts['excluded']
    return counts


def _annotation_to_infos(annotation: dict, config: dict, frame: int) -> list[dict]:
    scene_id = config['scene_id']
    bev = config.get('bev')
    annotation_config = config['annotations']
    excluded_visibility = set(EXCLUDED_ANNOTATION_VISIBILITY)
    infos: list[dict] = []
    for obj in annotation.get('objects', []):
        visibility = obj.get('visibility')
        if visibility in excluded_visibility:
            continue
        length, width, height = map(float, obj['size'])
        x, y, _ = map(float, obj['translation'])
        yaw = float(obj['rotation'])
        if bev is not None:
            x_min, x_max = map(float, bev['x_bound_m'])
            y_min, y_max = map(float, bev['y_bound_m'])
            if not (x_min <= x <= x_max and y_min <= y <= y_max):
                raise ValueError(f'{scene_id} frame {frame}: GT {(x, y)} outside configured BEV bounds.')
        velocity = list(map(float, obj.get('velocity', [0.0, 0.0, 0.0])))
        info = {
            'token': f'{scene_id}_{obj.get("token", "car")}',
            'category_name': annotation_config['category_name'],
            # Input S3-style labels use ground-contact XY; CRN expects box center Z.
            'translation': [x, y, height / 2.0],
            'size': [width, length, height],  # nuScenes: [width, length, height]
            'rotation': [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))],
            'velocity': (velocity + [0.0, 0.0, 0.0])[:3],
            'num_lidar_pts': 0,
            'num_radar_pts': 1,
        }
        if visibility is not None:
            info['visibility'] = visibility
        infos.append(info)
    return infos


def _paired_raw_frames(points_by_frame: dict, image_dir: Path, annotation_dir: Path,
                       image_template: str, annotation_template: str,
                       frame_offset: int) -> list[int]:
    """Return JSON/image frame IDs mapped back to radar IDs, even if radar is empty.

    points_by_frame is retained for call compatibility, not candidate selection.
    Mapping remains: camera/JSON frame = radar frame + frame_offset.
    """
    inventory = discover_camera_frames(image_dir, annotation_dir, image_template, annotation_template)
    print('[frames] ' + describe_camera_frames(inventory))
    return [frame - frame_offset for frame in inventory.frames]


def _prepare_single(config: dict, config_dir: Path, image_mode: str, dry_run: bool,
                    max_frames: int | None) -> None:
    inputs, output, calibration = config['inputs'], config['output'], config['calibration']
    scene_id = config['scene_id']
    data_root = _config_path(config_dir, output['data_root'])
    radar_csv = _config_path(config_dir, inputs['radar_csv'])
    image_dir = _config_path(config_dir, inputs['image_dir'])
    annotation_dir = _config_path(config_dir, inputs['annotation_dir'])
    image_template = inputs.get('image_filename_template', '{frame}.png')
    annotation_template = inputs.get('annotation_filename_template', '{frame}.json')
    timestamp_start = int(config.get('timestamp_start_us', 1700000000000000))
    timestamp_step = int(config.get('timestamp_step_us', 100000))
    key_prefix = scene_id
    case_id = str(config.get('case_id', scene_id))
    target_image_dir = data_root / 'samples' / 'CAM_FRONT'
    derived_dirs = {
        'raw': data_root / 'samples' / 'RADAR_FRONT',
        'bev': data_root / 'radar_bev_filter',
        'pv': data_root / 'radar_pv_filter',
        'depth': data_root / 'depth_gt',
    }
    world_to_camera = normalized_world_to_standard_camera(config)
    camera_to_world = np.linalg.inv(world_to_camera)
    intrinsics = calibration['camera']['intrinsics']
    k = np.array([[float(intrinsics['fx']), 0.0, float(intrinsics['cx'])],
                  [0.0, float(intrinsics['fy']), float(intrinsics['cy'])],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    image_w, image_h = int(calibration['camera']['image_width']), int(calibration['camera']['image_height'])
    radar_coordinate_mode = inputs.get('radar_coordinate_mode', 'without_xy')
    signal_feature_type = calibration['radar']['signal_feature']['type']
    points_by_frame = load_radar_csv(
        radar_csv, inputs['radar_columns'], radar_coordinate_mode, signal_feature_type)
    frame_offset = int(inputs.get('frame_id_offset', 0))
    paired = _paired_raw_frames(points_by_frame, image_dir, annotation_dir,
                                image_template, annotation_template, frame_offset)
    if not paired:
        raise FileNotFoundError(
            f'case {case_id}: no paired JSON/image frames. '
            f'Check image directory {image_dir}, annotation directory {annotation_dir}, '
            f'filename templates {image_template!r}/{annotation_template!r} and '
            f'frame_id_offset={frame_offset}.')
    selected = paired[:max_frames]
    print(f'[scene={scene_id}] input radar frames={len(points_by_frame)}; paired={len(paired)}; '
          f'selected={len(selected)}; frame offset={frame_offset}')
    missing_radar = sum(not points_by_frame.get(frame) for frame in selected)
    print(f'[radar] 所选帧无雷达记录={missing_radar}/{len(selected)}；这些帧保留并生成空雷达文件。')
    visibility_totals = {'full': 0, 'partial': 0, 'none': 0, 'missing': 0,
                         'excluded': 0, 'kept': 0}
    if radar_coordinate_mode == 'with_xy':
        print('[geometry] Radar input=with_xy; '
              f"local y positive={inputs.get('radar_xy_y_positive', 'left')}; ")
    else:
        print('[geometry] Radar input=without_xy; '
              f"Range={calibration['radar']['range_type']}; Angle=horizontal azimuth; ")
    if radar_coordinate_mode == 'with_xy':
        print(f"radar input=with_xy; return plane="
              f"{calibration['radar'].get('return_height_above_ground_m', 0.0)} m; "
              f"yaw={calibration['radar']['yaw_deg']} deg")
    else:
        print(f"radar input=without_xy; radar H={calibration['radar']['height_above_ground_m']} m; "
              f"return plane={calibration['radar'].get('return_height_above_ground_m', 0.0)} m; "
              f"yaw={calibration['radar']['yaw_deg']} deg")
    if dry_run:
        for raw_frame in selected:
            frame = raw_frame + frame_offset
            image_path = image_dir / _frame_name(image_template, frame)
            annotation_path = annotation_dir / _frame_name(annotation_template, frame)
            if not image_path.is_file():
                raise FileNotFoundError(f'Missing image for frame {frame}.')
            if not annotation_path.is_file():
                raise FileNotFoundError(f'Missing annotation for frame {frame}.')
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f'Cannot read image for frame {frame}: {image_path}')
            if image.shape[1] != image_w or image.shape[0] != image_h:
                raise ValueError(
                    f'Frame {frame}: image is {image.shape[1]}x{image.shape[0]}, but camera calibration declares '
                    f'{image_w}x{image_h}.  Do not reuse calibration after crop/resize/zoom changes.')
            annotation = json.loads(annotation_path.read_text(encoding='utf-8'))
            _validate_annotation(annotation, config, frame)
            counts = _visibility_counts(annotation, config)
            for name in visibility_totals:
                visibility_totals[name] += counts[name]
        print('[visibility] selected frames: '
              f"full={visibility_totals['full']}, partial={visibility_totals['partial']}, "
              f"none={visibility_totals['none']}, missing={visibility_totals['missing']}; "
              f"excluded={visibility_totals['excluded']}, retained={visibility_totals['kept']}")
        print('[DRY RUN PASS] All selected radar/image/annotation frames and calibration are valid; no files were written.')
        return

    split_by_frame, split_counts = chronological_split(selected, config)
    print(
        f'[dataset split] strategy={config["dataset_split"]["strategy"]}; '
        f'train/val/test={split_counts["train"]}/{split_counts["val"]}/{split_counts["test"]}')

    target_image_dir.mkdir(parents=True, exist_ok=True)
    for directory in derived_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    infos, summary = [], []
    infos_by_split = {name: [] for name in ('train', 'val', 'test')}
    train_pv_signal_values = []
    for raw_frame in selected:
        frame = raw_frame + frame_offset
        source_image = image_dir / _frame_name(image_template, frame)
        source_annotation = annotation_dir / _frame_name(annotation_template, frame)
        split_name = split_by_frame[raw_frame]
        key = f'{key_prefix}_{frame:06d}'
        target_image = target_image_dir / f'{key}{source_image.suffix.lower()}'
        _link_or_copy(source_image, target_image, image_mode)
        annotation = json.loads(source_annotation.read_text(encoding='utf-8'))
        _validate_annotation(annotation, config, frame)
        frame_visibility = _visibility_counts(annotation, config)
        for name in visibility_totals:
            visibility_totals[name] += frame_visibility[name]
        raw_rows: list[np.ndarray] = []
        bev_rows: list[list[float]] = []
        pv_rows: list[list[float]] = []
        depth_rows: list[list[float]] = []
        for point in points_by_frame.get(raw_frame, []):
            converted = radar_point_to_bev(point, config)
            if converted is None:
                continue
            xyz, radial_vxy = converted
            camera_xyz = world_to_camera @ np.append(xyz, 1.0)
            right, down, forward = camera_xyz[:3]
            raw = np.zeros(18, dtype=np.float32)
            raw[:3], raw[4], raw[5], raw[6:8], raw[8:10] = xyz, point['point_id'], point['snr'], radial_vxy, radial_vxy
            raw_rows.append(raw)
            bev_rows.append([xyz[0], xyz[1], xyz[2], point['snr'], radial_vxy[0], radial_vxy[1], 0.0])
            if forward > 0.1:
                u, v = float(k[0, 2] + k[0, 0] * right / forward), float(k[1, 2] + k[1, 1] * down / forward)
                if 0 <= u < image_w and 0 <= v < image_h:
                    pv_rows.append([u, v, forward, point['snr'], radial_vxy[0], radial_vxy[1], 0.0])
                    depth_rows.append([u, v, forward])
                    if split_name == 'train' and signal_feature_type != 'none':
                        train_pv_signal_values.append(point['snr'])
        np.asarray(raw_rows, dtype=np.float32).reshape(-1, 18).tofile(derived_dirs['raw'] / f'radar_{key}.pcd.bin')
        np.asarray(bev_rows, dtype=np.float32).reshape(-1, 7).tofile(derived_dirs['bev'] / f'radar_{key}.pcd.bin')
        np.asarray(pv_rows, dtype=np.float32).reshape(-1, 7).tofile(derived_dirs['pv'] / f'{key}.png.bin')
        np.asarray(depth_rows, dtype=np.float32).reshape(-1, 3).tofile(derived_dirs['depth'] / f'{key}.png.bin')
        annotations = _annotation_to_infos(annotation, config, frame)
        timestamp = timestamp_start + frame * timestamp_step
        camera = {
            'sample_token': key, 'timestamp': timestamp,
            'filename': f'samples/CAM_FRONT/{target_image.name}', 'height': image_h, 'width': image_w,
            'is_key_frame': True,
            'ego_pose': {'translation': [0.0, 0.0, 0.0], 'rotation': [1.0, 0.0, 0.0, 0.0]},
            'calibrated_sensor': {
                'translation': camera_to_world[:3, 3].astype(float).tolist(),
                'rotation': [float(v) for v in Quaternion(matrix=camera_to_world[:3, :3]).elements],
                'camera_intrinsic': k.astype(float).tolist(),
            },
            'radar_pv_filename': f'{key}.png', 'depth_filename': f'{key}.png',
        }
        info = {
            'case_id': case_id,
            'scene_name': f'roadside_{scene_id}', 'scene_token': f'scene_token_{scene_id}',
            'sample_token': key, 'timestamp': timestamp, 'frame_id': frame,
            'cam_infos': {'CAM_FRONT': camera},
            'lidar_infos': {'LIDAR_TOP': {
                'sample_token': key, 'timestamp': timestamp,
                'filename': f'radar_bev_filter/radar_{key}.pcd.bin',
                'ego_pose': {'translation': [0.0, 0.0, 0.0], 'rotation': [1.0, 0.0, 0.0, 0.0]},
                'calibrated_sensor': {'translation': [0.0, 0.0, 0.0], 'rotation': [1.0, 0.0, 0.0, 0.0]},
            }},
            'ann_infos': annotations, 'lidar_sweeps': [], 'cam_sweeps': [],
        }
        infos.append(info)
        infos_by_split[split_name].append(info)
        summary.append({'raw_frame': raw_frame, 'frame': frame, 'split': split_name,
                        'gt': len(annotations), 'visibility': frame_visibility,
                        'radar_raw': len(points_by_frame.get(raw_frame, [])),
                        'radar_bev': len(bev_rows), 'radar_pv': len(pv_rows)})
        print(f'[OK] split={split_name} raw/frame={raw_frame}/{frame}: '
              f'GT={len(annotations)} (excluded visibility={frame_visibility["excluded"]}), '
              f'radar BEV/PV={len(bev_rows)}/{len(pv_rows)}')

    signal_config = calibration['radar']['signal_feature']
    if signal_feature_type == 'none':
        signal_stats = {
            'feature_type': 'none', 'normalization': 'none', 'channel_value': 0.0,
            'source_points': 'disabled', 'config_fingerprint': radar_signal_config_fingerprint(config),
        }
        print('[RADAR SIGNAL] disabled; signal channel fixed to zero; no SNR column/statistics used.')
    else:
        observed = np.asarray(train_pv_signal_values, dtype=np.float64)
        observed_mean = float(observed.mean()) if observed.size else None
        observed_std = float(observed.std(ddof=0)) if observed.size else None
        observed_min = float(observed.min()) if observed.size else None
        observed_max = float(observed.max()) if observed.size else None
        if signal_config['normalization'] == 'auto_train':
            if observed.size < 2:
                raise ValueError('Training split has fewer than two radar PV signal points.')
            if not np.isfinite(observed_std) or observed_std <= 0:
                raise ValueError('Prepared radar PV signal has zero/invalid standard deviation.')
            effective_mean, effective_std = observed_mean, observed_std
        else:
            effective_mean = float(signal_config['mean'])
            effective_std = float(signal_config['std'])
        signal_stats = {
            'schema_version': 1, 'scene_id': scene_id,
            'feature_type': signal_config['type'], 'normalization': signal_config['normalization'],
            'population_std_ddof': 0, 'source_points': 'prepared_train_radar_pv_points',
            'count': int(observed.size), 'mean': effective_mean, 'std': effective_std,
            'observed_mean': observed_mean, 'observed_std': observed_std,
            'observed_min': observed_min, 'observed_max': observed_max,
            'prepared_frame_count': len(infos),
            'prepared_split_counts': {name: len(values) for name, values in infos_by_split.items()},
            'config_fingerprint': radar_signal_config_fingerprint(config),
        }
        stats_path = data_root / signal_config['stats_filename']
        with stats_path.open('w', encoding='utf-8') as handle:
            json.dump(signal_stats, handle, ensure_ascii=False, indent=2)
        print(
            f'[RADAR SIGNAL] type={signal_config["type"]}; '
            f'mode={signal_config["normalization"]}; train PV n={observed.size}; '
            f'mean={effective_mean:.9g}; std={effective_std:.9g}; saved={stats_path}')

    pkl_path = data_root / output['info_pkl_name']
    with pkl_path.open('wb') as handle:
        pickle.dump(infos, handle)
    split_pkl_paths = {}
    if config['dataset_split']['strategy'] != 'none':
        for name, split_infos in infos_by_split.items():
            split_path = data_root / output['info_pkl_names'][name]
            with split_path.open('wb') as handle:
                pickle.dump(split_infos, handle)
            split_pkl_paths[name] = str(split_path)
    manifest_path = data_root / f'{scene_id}_prepare_manifest.json'
    visibility_filter = list(EXCLUDED_ANNOTATION_VISIBILITY)
    print('[VISIBILITY] exclude=' + ','.join(visibility_filter) + '; '
          f"full={visibility_totals['full']}, partial={visibility_totals['partial']}, "
          f"none={visibility_totals['none']}, missing={visibility_totals['missing']}; "
          f"excluded={visibility_totals['excluded']}, retained={visibility_totals['kept']}")
    with manifest_path.open('w', encoding='utf-8') as handle:
        json.dump({'scene_id': scene_id, 'config': config, 'prepared_frames': summary,
                   'frame_selection_policy': FRAME_SELECTION_POLICY,
                   'visibility_filter': visibility_filter,
                   'visibility_statistics': visibility_totals,
                   'radar_signal_statistics': signal_stats,
                   'radar_coordinate_mode': radar_coordinate_mode,
                   'geometry': (
                       '[x,y]=R_yaw*[x_radar,y_radar]+radar_xy'
                       if radar_coordinate_mode == 'with_xy' else
                       'r_xy=sqrt(R^2-(H-z_return)^2); '
                       '[x,y]=R_yaw*[r_xy*cos(angle),r_xy*sin(angle)]+radar_xy')},
                  handle, ensure_ascii=False, indent=2)
    print(f'[DONE] frames={len(infos)}; all_pkl={pkl_path}; split_pkls={split_pkl_paths}; '
          f'manifest={manifest_path}')


def _case_config(config: dict, config_dir: Path, case: dict, index: int,
                 temporary_root: Path) -> dict:
    """Build an isolated single-case config while retaining shared calibration/model settings."""
    child = copy.deepcopy(config)
    parent_inputs = config['inputs']
    child_scene_id = f'{config["scene_id"]}_{case["case_id"]}'
    child['scene_id'] = child_scene_id
    child['case_id'] = str(case['case_id'])
    child['inputs'] = {
        key: case.get(key, parent_inputs.get(key))
        for key in ('radar_csv', 'image_dir', 'annotation_dir')
    }
    child['inputs'].update({
        'radar_coordinate_mode': parent_inputs.get('radar_coordinate_mode', 'without_xy'),
        'radar_xy_y_positive': parent_inputs.get('radar_xy_y_positive', 'left'),
        'radar_columns': copy.deepcopy(parent_inputs['radar_columns']),
        'image_filename_template': case.get(
            'image_filename_template', parent_inputs.get('image_filename_template', '{frame}.png')),
        'annotation_filename_template': case.get(
            'annotation_filename_template', parent_inputs.get('annotation_filename_template', '{frame}.json')),
        'frame_id_offset': int(case.get('frame_id_offset', parent_inputs.get('frame_id_offset', 0))),
    })
    # Relative case paths remain relative to the original scene config, not this temporary config.
    for key in ('radar_csv', 'image_dir', 'annotation_dir'):
        child['inputs'][key] = str(_config_path(config_dir, child['inputs'][key]))
    if config['dataset_split']['strategy'] == 'within_case_chronological':
        child['dataset_split'] = copy.deepcopy(config['dataset_split'])
    else:
        child['dataset_split'] = {'strategy': 'none'}
    child['output']['data_root'] = str(temporary_root / child_scene_id)
    child['output']['info_pkl_name'] = f'{child_scene_id}_all.pkl'
    child['output']['info_pkl_names'] = {
        name: f'{child_scene_id}_{name}.pkl' for name in ('train', 'val', 'test')
    }
    # Individual child runs only collect raw moments; final auto_train parameters
    # are calculated below from train cases only.
    signal = child['calibration']['radar']['signal_feature']
    if signal['type'] != 'none':
        signal['normalization'] = 'manual'
        signal.setdefault('mean', 0.0)
        signal.setdefault('std', 1.0)
    # Keep case timelines distinct for downstream tools that inspect timestamps.
    child['timestamp_start_us'] = int(config.get('timestamp_start_us', 1700000000000000)) + index * 10**12
    return child


def _seed_reused_case_images(config: dict, config_dir: Path, case_root: Path,
                             data_root: Path, max_frames: int | None,
                             create_links: bool = True) -> None:
    """For image-mode=none, link already prepared images into the temporary case workspace."""
    inputs = config['inputs']
    radar_csv = _config_path(config_dir, inputs['radar_csv'])
    points_by_frame = load_radar_csv(
        radar_csv, inputs['radar_columns'], inputs.get('radar_coordinate_mode', 'without_xy'),
        config['calibration']['radar']['signal_feature']['type'])
    offset = int(inputs.get('frame_id_offset', 0))
    image_dir = _config_path(config_dir, inputs['image_dir'])
    annotation_dir = _config_path(config_dir, inputs['annotation_dir'])
    image_template = inputs.get('image_filename_template', '{frame}.png')
    annotation_template = inputs.get('annotation_filename_template', '{frame}.json')
    camera_dir = case_root / 'samples' / 'CAM_FRONT'
    frames = _paired_raw_frames(points_by_frame, image_dir, annotation_dir,
                                image_template, annotation_template, offset)
    for raw_frame in frames[:max_frames]:
        frame = raw_frame + offset
        source_image = image_dir / _frame_name(image_template, frame)
        key = f'{config["scene_id"]}_{frame:06d}'
        prepared_image = data_root / 'samples' / 'CAM_FRONT' / f'{key}{source_image.suffix.lower()}'
        if not prepared_image.is_file():
            raise FileNotFoundError(
                f'--image-mode none requires an already prepared image: {prepared_image}. '
                'Run prepare once with --image-mode symlink or copy first.')
        if prepared_image.is_symlink():
            matches_source = prepared_image.resolve() == source_image.resolve()
        else:
            matches_source = filecmp.cmp(prepared_image, source_image, shallow=False)
        if not matches_source:
            raise ValueError(
                f'Existing prepared image does not match case {config.get("case_id", config["scene_id"])} '
                f'frame {frame}: {prepared_image}. Use a fresh data_root or re-prepare with '
                '`--image-mode symlink`/`copy`.')
        if create_links:
            camera_dir.mkdir(parents=True, exist_ok=True)
            target = camera_dir / prepared_image.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(prepared_image.resolve())


def _merge_case_tree(source: Path, destination: Path, *, protect_existing: bool = False) -> None:
    """Merge generated files, treating identical symlink/image outputs as idempotent."""
    destination.mkdir(parents=True, exist_ok=True)
    for source_item in source.iterdir():
        target = destination / source_item.name
        if source_item.is_dir() and not source_item.is_symlink():
            if target.exists() and not target.is_dir():
                raise FileExistsError(f'Cannot merge directory over non-directory: {target}')
            _merge_case_tree(source_item, target, protect_existing=protect_existing)
            continue
        if source_item.is_symlink():
            source_target = source_item.resolve()
            if target.is_symlink() and target.resolve() == source_target:
                continue
            if target.exists() or target.is_symlink():
                raise FileExistsError(f'Existing prepared image points elsewhere: {target}')
            target.symlink_to(source_target)
            continue
        if protect_existing and target.is_file():
            if filecmp.cmp(source_item, target, shallow=False):
                continue
            raise FileExistsError(
                f'Existing prepared image differs from source: {target}. '
                'Choose a fresh data_root or remove the stale prepared image explicitly.')
        if target.exists() and target.is_dir():
            raise FileExistsError(f'Cannot merge file over directory: {target}')
        shutil.copy2(source_item, target)


def _merge_case_signal_statistics(case_stats: list[tuple[str, str, dict]], signal_config: dict) -> dict:
    """Pool signal moments using training cases only; cases are never frame-split."""
    selected = [(case_id, stats) for case_id, split, stats in case_stats if split == 'train']
    count = sum(int(stats['count']) for _, stats in selected)
    nonempty = [(case_id, stats) for case_id, stats in selected if int(stats['count']) > 0]
    if signal_config['normalization'] == 'auto_train':
        if count < 2 or not nonempty:
            raise ValueError('Training cases contain fewer than two radar PV signal points.')
        mean = sum(int(stats['count']) * float(stats['observed_mean'])
                   for _, stats in nonempty) / count
        variance = sum(
            int(stats['count']) * (
                float(stats['observed_std']) ** 2 + (float(stats['observed_mean']) - mean) ** 2)
            for _, stats in nonempty
        ) / count
        std = float(np.sqrt(max(variance, 0.0)))
        if not np.isfinite(std) or std <= 0:
            raise ValueError('Training-case radar PV signal has zero/invalid standard deviation.')
        effective_mean, effective_std = float(mean), std
    else:
        effective_mean = float(signal_config['mean'])
        effective_std = float(signal_config['std'])
    observed_mean = (
        sum(int(stats['count']) * float(stats['observed_mean']) for _, stats in nonempty) / count
        if count else None)
    observed_min = min((stats['observed_min'] for _, stats in nonempty), default=None)
    observed_max = max((stats['observed_max'] for _, stats in nonempty), default=None)
    return {
        'count': count, 'mean': effective_mean, 'std': effective_std,
        'observed_mean': observed_mean,
        'observed_std': (float(np.sqrt(sum(
            int(stats['count']) * (float(stats['observed_std']) ** 2 +
                                   (float(stats['observed_mean']) - observed_mean) ** 2)
            for _, stats in nonempty) / count)) if count else None),
        'observed_min': observed_min, 'observed_max': observed_max,
        'train_cases': [case_id for case_id, _ in selected],
    }


def prepare(config: dict, config_dir: Path, image_mode: str, dry_run: bool,
            max_frames: int | None) -> None:
    if max_frames is not None and max_frames < 1:
        raise ValueError('--max-frames must be positive when specified.')
    if not dry_run:
        data_root = _config_path(config_dir, config['output']['data_root'])
        filenames = [config['output']['info_pkl_name'],
                     *config['output'].get('info_pkl_names', {}).values(),
                     f'{config["scene_id"]}_prepare_manifest.json']
        conflicts = [data_root / name for name in filenames
                     if (data_root / name).exists() or (data_root / name).is_symlink()]
        if conflicts:
            raise FileExistsError(
                f'Prepared index/manifest already exists: {conflicts[0]}. '
                'Use a new output.data_root; existing data will not be overwritten.')
    cases = config['inputs'].get('cases')
    if cases is None:
        _prepare_single(config, config_dir, image_mode, dry_run, max_frames)
        return

    data_root = _config_path(config_dir, config['output']['data_root'])
    split_strategy = config['dataset_split']['strategy']
    print(f'[multi-case] cases={len(cases)}; split={split_strategy}; '
          f'max-frames-per-case={max_frames if max_frames is not None else "all"}')
    if dry_run:
        for index, case in enumerate(cases):
            temporary_root = Path(tempfile.gettempdir()) / 'crn_scene_dry_run'
            child = _case_config(config, config_dir, case, index, temporary_root)
            print(f'[case={case["case_id"]}] assigned split={case["split"]}')
            if image_mode == 'none':
                _seed_reused_case_images(
                    child, config_dir, temporary_root / child['scene_id'], data_root,
                    max_frames, create_links=False)
            _prepare_single(child, config_dir, image_mode, True, max_frames)
        print('[DRY RUN PASS] All cases passed; no files were written.')
        return

    data_root.mkdir(parents=True, exist_ok=True)
    all_infos, infos_by_split = [], {name: [] for name in ('train', 'val', 'test')}
    prepared_frames, case_stats, case_frame_counts, case_split_counts = [], [], {}, {}
    visibility_totals = {'full': 0, 'partial': 0, 'none': 0, 'missing': 0,
                         'excluded': 0, 'kept': 0}
    with tempfile.TemporaryDirectory(prefix='crn_multi_case_') as temporary_dir:
        temporary_root = Path(temporary_dir)
        for index, case in enumerate(cases):
            case_id, case_split = case['case_id'], case['split']
            child = _case_config(config, config_dir, case, index, temporary_root)
            print(f'[case={case_id}] assigned split={case_split}')
            case_root = Path(child['output']['data_root'])
            if image_mode == 'none':
                _seed_reused_case_images(child, config_dir, case_root, data_root, max_frames)
            _prepare_single(child, config_dir, image_mode, False, max_frames)
            with (case_root / child['output']['info_pkl_name']).open('rb') as handle:
                case_infos = pickle.load(handle)
            signal_disabled = (
                config['calibration']['radar']['signal_feature']['type'] == 'none')
            if not signal_disabled:
                with (case_root / config['calibration']['radar']['signal_feature']['stats_filename']).open(
                        encoding='utf-8') as handle:
                    stats = json.load(handle)
            if split_strategy == 'within_case_chronological':
                case_infos_by_split = {}
                for split_name in ('train', 'val', 'test'):
                    split_path = case_root / child['output']['info_pkl_names'][split_name]
                    with split_path.open('rb') as handle:
                        case_infos_by_split[split_name] = pickle.load(handle)
                if not signal_disabled:
                    case_stats.append((case_id, 'train', stats))
            else:
                case_infos_by_split = {case_split: case_infos}
                if not signal_disabled:
                    case_stats.append((case_id, case_split, stats))
            case_frame_counts[case_id] = len(case_infos)
            case_split_counts[case_id] = {
                name: len(values) for name, values in case_infos_by_split.items()
            }
            all_infos.extend(case_infos)
            for split_name, split_infos in case_infos_by_split.items():
                infos_by_split[split_name].extend(split_infos)
            manifest_file = case_root / f'{child["scene_id"]}_prepare_manifest.json'
            case_manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
            case_visibility = case_manifest.get('visibility_statistics', {})
            for name in visibility_totals:
                visibility_totals[name] += int(case_visibility.get(name, 0))
            for row in case_manifest['prepared_frames']:
                prepared_frames.append({
                    **row, 'case_id': case_id,
                    'split': (row['split'] if split_strategy == 'within_case_chronological'
                              else case_split),
                })
            if image_mode != 'none':
                source, destination = case_root / 'samples' / 'CAM_FRONT', data_root / 'samples' / 'CAM_FRONT'
                if source.exists():
                    _merge_case_tree(source, destination, protect_existing=True)
            for relative_dir in (
                    'samples/RADAR_FRONT', 'radar_bev_filter', 'radar_pv_filter', 'depth_gt'):
                source, destination = case_root / relative_dir, data_root / relative_dir
                if source.exists():
                    _merge_case_tree(source, destination)

    if not infos_by_split['train']:
        raise ValueError('No usable frames were prepared for the train cases.')
    assigned_splits = ({'train', 'test'} if split_strategy == 'within_case_chronological'
                       else {case['split'] for case in cases})
    for split_name in sorted(assigned_splits - {'train'}):
        if not infos_by_split[split_name]:
            raise ValueError(
                f'Cases are assigned to split=`{split_name}`, but no usable frames were prepared. '
                'Check the radar frame IDs and matching image/annotation files.')
    if config['training']['validate_during_training'] and not infos_by_split['val']:
        raise ValueError('No usable frames were prepared for val cases, but training validation is enabled.')

    output = config['output']
    all_path = data_root / output['info_pkl_name']
    with all_path.open('wb') as handle:
        pickle.dump(all_infos, handle)
    split_paths = {}
    for split_name, split_infos in infos_by_split.items():
        split_path = data_root / output['info_pkl_names'][split_name]
        with split_path.open('wb') as handle:
            pickle.dump(split_infos, handle)
        split_paths[split_name] = str(split_path)

    signal_config = config['calibration']['radar']['signal_feature']
    if signal_config['type'] == 'none':
        signal_stats = {
            'feature_type': 'none', 'normalization': 'none', 'channel_value': 0.0,
            'source_points': 'disabled', 'config_fingerprint': radar_signal_config_fingerprint(config),
        }
    else:
        pooled = _merge_case_signal_statistics(case_stats, signal_config)
        signal_stats = {
            'schema_version': 1, 'scene_id': config['scene_id'],
            'feature_type': signal_config['type'], 'normalization': signal_config['normalization'],
            'population_std_ddof': 0, 'source_points': 'prepared_train_radar_pv_points',
            **pooled, 'prepared_frame_count': len(all_infos),
            'prepared_split_counts': {name: len(values) for name, values in infos_by_split.items()},
            'config_fingerprint': radar_signal_config_fingerprint(config),
        }
        stats_path = data_root / signal_config['stats_filename']
        stats_path.write_text(json.dumps(signal_stats, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {
        'scene_id': config['scene_id'], 'config': config,
        'frame_selection_policy': FRAME_SELECTION_POLICY,
        'visibility_filter': list(EXCLUDED_ANNOTATION_VISIBILITY),
        'visibility_statistics': visibility_totals,
        'dataset_split_strategy': split_strategy,
        'case_splits': {case['case_id']: case['split'] for case in cases},
        'case_frame_counts': case_frame_counts, 'case_split_counts': case_split_counts,
        'prepared_frames': prepared_frames,
        'radar_signal_statistics': signal_stats,
        'radar_coordinate_mode': config['inputs'].get('radar_coordinate_mode', 'without_xy'),
    }
    manifest_path = data_root / f'{config["scene_id"]}_prepare_manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[multi-case summary] ' + ', '.join(
        f'{name}={len(values)}' for name, values in infos_by_split.items()))
    print('[VISIBILITY] exclude=' + ','.join(manifest['visibility_filter']) + '; '
          f"full={visibility_totals['full']}, partial={visibility_totals['partial']}, "
          f"none={visibility_totals['none']}, missing={visibility_totals['missing']}; "
          f"excluded={visibility_totals['excluded']}, retained={visibility_totals['kept']}")
    if signal_config['type'] == 'none':
        print('[RADAR SIGNAL] disabled; signal channel fixed to zero; no signal statistics required.')
    else:
        print(f'[RADAR SIGNAL] normalization={signal_config["normalization"]}; '
              f'train PV n={pooled["count"]}; mean={pooled["mean"]:.9g}; std={pooled["std"]:.9g}')
    print(f'[DONE] cases={len(cases)}; frames={len(all_infos)}; all_pkl={all_path}; '
          f'split_pkls={split_paths}; manifest={manifest_path}')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    validate_parser = subparsers.add_parser('validate', help='Check raw paths and geometry without writes.')
    validate_parser.add_argument('--config', type=Path, required=True)
    prepare_parser = subparsers.add_parser(
        'prepare', aliases=['run'], help='Prepare model data without a wizard or automatic preview.')
    prepare_parser.add_argument('--config', type=Path, required=True)
    prepare_parser.add_argument('--image-mode', choices=('symlink', 'copy', 'none'), default='symlink')
    prepare_parser.add_argument('--dry-run', action='store_true', help='Check selected frames without writes.')
    prepare_parser.add_argument('--max-frames', type=int, default=None, help='First N paired frames per case.')
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    config, config_dir = load_config(args.config)
    if args.command == 'validate':
        print(f'[PASS] scene={config["scene_id"]}; paths and static geometry are valid.')
        return
    if args.command == 'run':
        print('[INFO] run is a compatibility alias for prepare; no automatic preflight is performed.')
    prepare(config, config_dir, args.image_mode, args.dry_run, args.max_frames)


if __name__ == '__main__':
    main()
