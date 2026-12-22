#!/usr/bin/env python3
"""In-memory adapter interface for client-world (+X right, +Y forward, +Z up) scenes.

No intermediate per-frame JSON files, no second scene config JSON, no edits to
original radar CSVs / original JSONs, and no edits to existing CRN scripts.

Prerequisites in your single ``configs/scene.json``:
  - ``calibration.coordinate_convention``: ``world_forward_left_up__camera_right_down_forward``
  - ``calibration.ground_z_world_m``: ``0.0`` (or actual ground Z)
  - ``calibration.camera.world_to_camera_4x4``: CRN-rotated matrix ``[c1, -c0, c2, c3]``
  - ``inputs.radar_coordinate_mode``: ``with_xy``
  - ``inputs.radar_xy_y_positive``: ``right``
  - ``inputs.radar_columns``: ``{"frame": ..., "x": "Y", "y": "X", "radial_speed": ...}``

Usage:
  python scripts/data/patch.py preview \
      --config configs/scene.json --rotation-mode y_ccw --case-id case1 --max-frames 5

  python scripts/data/patch.py prepare \
      --config configs/scene.json --rotation-mode y_ccw
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


ROTATION_MODES = ('x_ccw', 'y_ccw', 'y_cw')


def wrap_pi(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def convert_xy_to_crn(
    x_client: float,
    y_client: float,
    origin_offset_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Rotate (+X right, +Y forward) by -90 deg around +Z after optional origin shift."""
    dx = float(x_client) - float(origin_offset_xy[0])
    dy = float(y_client) - float(origin_offset_xy[1])
    return dy, -dx


def convert_yaw_to_crn(yaw_rad: float, rotation_mode: str) -> float:
    """Convert annotation yaw (radians) to CRN standard (+X forward, CCW positive)."""
    yaw = float(yaw_rad)
    if rotation_mode == 'x_ccw':
        return wrap_pi(yaw - math.pi / 2.0)
    if rotation_mode == 'y_ccw':
        return wrap_pi(yaw)
    if rotation_mode == 'y_cw':
        return wrap_pi(-yaw)
    raise ValueError(f'Unsupported rotation_mode={rotation_mode!r}; choose from {ROTATION_MODES}.')


def convert_extrinsics_4x4(
    matrix: list[list[float]],
    origin_offset_xy: tuple[float, float] = (0.0, 0.0),
) -> list[list[float]]:
    """Transform client-world extrinsics_matrix_4x4 into CRN standard world."""
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError('extrinsics_matrix_4x4 must be 4x4.')
    x0, y0 = float(origin_offset_xy[0]), float(origin_offset_xy[1])
    converted: list[list[float]] = []
    for r_idx, row in enumerate(matrix):
        c0, c1, c2, c3 = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        new_c3 = (c0 * x0 + c1 * y0 + c3) if r_idx < 3 else c3
        converted.append([c1, -c0, c2, new_c3])
    return converted


def transform_annotation_inplace(
    annotation: dict[str, Any],
    rotation_mode: str,
    origin_offset_xy: tuple[float, float] = (0.0, 0.0),
    stats: dict[str, Any] | None = None,
) -> None:
    """Transform one in-memory annotation dict from client world to CRN standard world."""
    if 'extrinsics_matrix_4x4' in annotation:
        annotation['extrinsics_matrix_4x4'] = convert_extrinsics_4x4(
            annotation['extrinsics_matrix_4x4'], origin_offset_xy)

    for obj in annotation.get('objects', []):
        tx, ty, tz = (float(v) for v in obj['translation'])
        nx, ny = convert_xy_to_crn(tx, ty, origin_offset_xy)
        obj['translation'] = [nx, ny, tz]
        new_yaw = convert_yaw_to_crn(float(obj['rotation']), rotation_mode)
        obj['rotation'] = new_yaw

        if stats is not None:
            stats['xs'].append(nx)
            stats['ys'].append(ny)

        if 'velocity' in obj and len(obj['velocity']) >= 2:
            vx, vy = float(obj['velocity'][0]), float(obj['velocity'][1])
            nvx, nvy = convert_xy_to_crn(vx, vy, (0.0, 0.0))
            obj['velocity'] = [nvx, nvy, *[float(v) for v in obj['velocity'][2:]]]
            if stats is not None and math.hypot(nvx, nvy) > 0.5:
                vel_angle = math.atan2(nvy, nvx)
                stats['vel_diffs'].append(math.degrees(abs(wrap_pi(new_yaw - vel_angle))))


def _warn_if_config_looks_unconverted(config_path: Path) -> None:
    from config.scene_config import load_scene_config
    scene = load_scene_config(config_path)
    inputs = scene.raw['inputs']
    if inputs.get('radar_coordinate_mode') == 'with_xy' and inputs.get('radar_xy_y_positive') != 'right':
        print(
            '[WARNING] inputs.radar_xy_y_positive is not "right". When converting client '
            '(+X right, +Y forward) CSV without editing the file, scene.json normally maps '
            'x="Y", y="X" and sets radar_xy_y_positive="right".')


@contextmanager
def _patched_annotation_validation(
    rotation_mode: str,
    origin_offset_xy: tuple[float, float],
):
    from scripts.data import preview_scene_projection, scene_preprocess_interface

    orig_preprocess_validate = scene_preprocess_interface._validate_annotation
    orig_preview_validate = preview_scene_projection._validate_annotation
    stats: dict[str, Any] = {'frames': 0, 'xs': [], 'ys': [], 'vel_diffs': []}

    def wrapped_validate(annotation: dict[str, Any], config: dict[str, Any], frame: int) -> None:
        transform_annotation_inplace(annotation, rotation_mode, origin_offset_xy, stats)
        stats['frames'] += 1
        orig_preprocess_validate(annotation, config, frame)

    scene_preprocess_interface._validate_annotation = wrapped_validate
    preview_scene_projection._validate_annotation = wrapped_validate
    try:
        yield stats
    finally:
        scene_preprocess_interface._validate_annotation = orig_preprocess_validate
        preview_scene_projection._validate_annotation = orig_preview_validate


def _print_stats(stats: dict[str, Any], rotation_mode: str) -> None:
    xs, ys, diffs = stats['xs'], stats['ys'], stats['vel_diffs']
    print(
        f'[client-adapter] in-memory converted frames={stats["frames"]} | '
        f'objects={len(xs)} | rotation_mode={rotation_mode}')
    if xs:
        print(
            f'[client-adapter] CRN GT range: X(forward)=[{min(xs):.2f}, {max(xs):.2f}] m, '
            f'Y(left)=[{min(ys):.2f}, {max(ys):.2f}] m')
    if diffs:
        aligned = sum(d < 25.0 for d in diffs) / len(diffs)
        print(
            f'[client-adapter] velocity-vs-yaw check (moving={len(diffs)}): '
            f'mean_diff={sum(diffs) / len(diffs):.1f} deg | within_25deg={aligned:.1%}')
        if aligned < 0.5:
            print(
                '[WARNING] Converted yaw disagrees with velocity direction on most moving objects! '
                'Check --rotation-mode (x_ccw / y_ccw / y_cw).')


def run_preview(args: argparse.Namespace) -> None:
    from scripts.data import preview_scene_projection

    _warn_if_config_looks_unconverted(args.config)
    forward_argv = ['--config', str(args.config), '--max-frames', str(args.max_frames)]
    if args.case_id:
        forward_argv.extend(['--case-id', args.case_id])
    if args.frames:
        forward_argv.extend(['--frames', args.frames])
    if args.seed is not None:
        forward_argv.extend(['--seed', str(args.seed)])
    if args.out_dir is not None:
        forward_argv.extend(['--out-dir', str(args.out_dir)])

    origin_offset = (float(args.origin_xy_offset[0]), float(args.origin_xy_offset[1]))
    with _patched_annotation_validation(args.rotation_mode, origin_offset) as stats:
        preview_scene_projection.main(forward_argv)
    _print_stats(stats, args.rotation_mode)


def run_prepare(args: argparse.Namespace) -> None:
    from scripts.data import scene_preprocess_interface

    _warn_if_config_looks_unconverted(args.config)
    forward_argv = ['prepare', '--config', str(args.config), '--image-mode', args.image_mode]
    if args.dry_run:
        forward_argv.append('--dry-run')
    if args.max_frames is not None:
        forward_argv.extend(['--max-frames', str(args.max_frames)])

    origin_offset = (float(args.origin_xy_offset[0]), float(args.origin_xy_offset[1]))
    with _patched_annotation_validation(args.rotation_mode, origin_offset) as stats:
        scene_preprocess_interface.main(forward_argv)
    _print_stats(stats, args.rotation_mode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    def add_common_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument('--config', type=Path, required=True, help='Single CRN scene.json path.')
        sub.add_argument(
            '--rotation-mode', choices=ROTATION_MODES, required=True,
            help='Zero-angle & sign convention of `rotation` in raw client JSON: '
                 'x_ccw (0=+X right, CCW+), y_ccw (0=+Y forward, CCW+), y_cw (0=+Y forward, CW+).',
        )
        sub.add_argument(
            '--origin-xy-offset', type=float, nargs=2, default=(0.0, 0.0), metavar=('X0', 'Y0'),
            help='Optional client-world origin shift (X0, Y0) mapped to CRN (0, 0). Default: 0 0.',
        )

    preview = subparsers.add_parser('preview', help='Run projection preview with in-memory JSON conversion.')
    add_common_args(preview)
    preview.add_argument('--frames', help='Comma-separated final frame IDs, e.g. 112,120,150.')
    preview.add_argument('--case-id', help='Required for multi-case configs; choose one case to preview.')
    preview.add_argument('--max-frames', type=int, default=5)
    preview.add_argument('--seed', type=int, default=None)
    preview.add_argument('--out-dir', type=Path, default=None)

    prepare = subparsers.add_parser('prepare', help='Run CRN prepare with in-memory JSON conversion.')
    add_common_args(prepare)
    prepare.add_argument('--image-mode', choices=('symlink', 'copy', 'none'), default='symlink')
    prepare.add_argument('--dry-run', action='store_true')
    prepare.add_argument('--max-frames', type=int, default=None)

    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == 'preview':
        run_preview(args)
    elif args.command == 'prepare':
        run_prepare(args)
    else:
        raise ValueError(f'Unknown command: {args.command}')


if __name__ == '__main__':
    main()
