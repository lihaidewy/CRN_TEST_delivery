"""Shared detection metrics, box conversion and drawing; no model/S3 imports."""
from __future__ import annotations

import csv
import cv2
import numpy as np
from pyquaternion import Quaternion

DISTANCE_BINS = (0.0, 50.0, 100.0, 150.0, 200.0, 240.0)
BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

def make_corners(length: float, width: float, height: float, center: np.ndarray, yaw: float) -> np.ndarray:
    """Return 8 S3-world corners for a box whose center is ``center``."""
    local = np.array([
        [ length / 2,  width / 2, -height / 2],
        [ length / 2, -width / 2, -height / 2],
        [-length / 2, -width / 2, -height / 2],
        [-length / 2,  width / 2, -height / 2],
        [ length / 2,  width / 2,  height / 2],
        [ length / 2, -width / 2,  height / 2],
        [-length / 2, -width / 2,  height / 2],
        [-length / 2,  width / 2,  height / 2],
    ], dtype=np.float64)
    rotation = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw),  np.cos(yaw), 0.0],
        [0.0,          0.0,         1.0],
    ], dtype=np.float64)
    return local @ rotation.T + center[None, :]


def gt_box(annotation: dict) -> dict:
    center = np.asarray(annotation['translation'], dtype=np.float64)
    orientation = Quaternion(annotation['rotation'])
    forward = orientation.rotation_matrix @ np.array([1.0, 0.0, 0.0])
    # pkl annotation follows nuScenes Box convention [width, length, height].
    # Rendering is clearer in physical [length, width, height] order.
    stored_width, stored_length, height = map(float, annotation['size'])
    return {
        'token': annotation.get('token', ''),
        'center': center,
        'size': np.array([stored_length, stored_width, height], dtype=np.float64),
        'yaw': float(np.arctan2(forward[1], forward[0])),
    }


def prediction_box(box: np.ndarray, corners: np.ndarray, score: float, label: int,
                   class_names: list[str]) -> dict:
    """Read a decoded LiDAR box using its native X/Y/Z size and yaw convention.

    ``CenterPointBBoxCoder`` produces [x, y, z, x_size, y_size, z_size, yaw].
    ``CenterHead.get_bboxes`` converts z from the gravity centre to bottom
    centre before constructing ``LiDARInstance3DBoxes``.  The latter's
    ``corners`` property is therefore the authoritative geometry for drawing;
    no legacy yaw-minus-90-degree correction is applied to S3.
    """
    x, y, bottom_z, length, width, height, yaw = map(float, box[:7])
    return {
        'center': np.array([x, y, bottom_z + height / 2.0], dtype=np.float64),
        'size': np.array([length, width, height], dtype=np.float64),
        'corners': np.asarray(corners, dtype=np.float64),
        'yaw': yaw,
        'raw_yaw': yaw,
        'score': float(score),
        'label': int(label),
        'class_name': class_names[int(label)] if 0 <= int(label) < len(class_names) else f'class_{int(label)}',
        'velocity': [float(box[7]) if len(box) > 7 else 0.0, float(box[8]) if len(box) > 8 else 0.0],
    }


def camera_world_to_standard(cam_info: dict) -> np.ndarray:
    """Read standard-camera calibration stored by build_s3s_smoke_data.py."""
    sensor = cam_info['calibrated_sensor']
    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, :3] = Quaternion(sensor['rotation']).rotation_matrix
    camera_to_world[:3, 3] = np.asarray(sensor['translation'], dtype=np.float64)
    return np.linalg.inv(camera_to_world)


def project_corners(corners_world: np.ndarray, world_to_camera: np.ndarray, intrinsic: np.ndarray):
    """Project corners in CRN's standard pinhole frame: [right, down, forward]."""
    homogeneous = np.concatenate((corners_world, np.ones((len(corners_world), 1))), axis=1)
    camera = (world_to_camera @ homogeneous.T).T[:, :3]
    forward = camera[:, 2]
    valid = forward > 0.1
    pixels = np.full((len(corners_world), 2), np.nan, dtype=np.float64)
    if valid.any():
        pixels[valid, 0] = intrinsic[0, 0] * camera[valid, 0] / forward[valid] + intrinsic[0, 2]
        pixels[valid, 1] = intrinsic[1, 1] * camera[valid, 1] / forward[valid] + intrinsic[1, 2]
    return pixels, valid


def draw_box(image: np.ndarray, pixels: np.ndarray, valid: np.ndarray, color: tuple[int, int, int], label: str) -> bool:
    """Draw only visible, in-front cuboid segments; return whether anything was drawn."""
    image_height, image_width = image.shape[:2]
    drawn = False
    for start, end in BOX_EDGES:
        if not (valid[start] and valid[end]):
            continue
        p0, p1 = pixels[start], pixels[end]
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue
        line = np.vstack((p0, p1))
        if line[:, 0].max() < 0 or line[:, 0].min() >= image_width or line[:, 1].max() < 0 or line[:, 1].min() >= image_height:
            continue
        cv2.line(image, tuple(np.rint(p0).astype(int)), tuple(np.rint(p1).astype(int)), color, 3, cv2.LINE_AA)
        drawn = True
    if drawn:
        anchor_candidates = pixels[valid & np.isfinite(pixels).all(axis=1)]
        anchor = np.rint(anchor_candidates[np.argmin(anchor_candidates[:, 1])]).astype(int)
        anchor[0] = int(np.clip(anchor[0], 0, image_width - 1))
        anchor[1] = int(np.clip(anchor[1] - 6, 20, image_height - 1))
        cv2.putText(image, label, tuple(anchor), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return drawn


def match_bev(gt_boxes: list[dict], pred_boxes: list[dict], threshold: float):
    """Score-independent greedy one-to-one match by ascending BEV distance."""
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, prediction in enumerate(pred_boxes):
            distance = float(np.linalg.norm(gt['center'][:2] - prediction['center'][:2]))
            if distance <= threshold:
                pairs.append((distance, gi, pi))
    pairs.sort(key=lambda item: item[0])
    used_gt, used_pred, matches = set(), set(), []
    for distance, gi, pi in pairs:
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi)
            used_pred.add(pi)
            matches.append((gi, pi, distance))
    return matches, [i for i in range(len(gt_boxes)) if i not in used_gt], [i for i in range(len(pred_boxes)) if i not in used_pred]


def distance_bin(distance: float) -> str | None:
    for left, right in zip(DISTANCE_BINS[:-1], DISTANCE_BINS[1:]):
        if left <= distance < right:
            return f'{int(left)}-{int(right)}m'
    return None


def empty_stats() -> dict:
    names = [f'{int(left)}-{int(right)}m' for left, right in zip(DISTANCE_BINS[:-1], DISTANCE_BINS[1:])]
    return {
        'frames': 0, 'gt': 0, 'predictions': 0, 'tp': 0,
        'ate_2d': [], 'lon_abs': [], 'lat_abs': [], 'aoe_rad': [],
        'bins': {name: {'gt': 0, 'tp': 0, 'fp': 0, 'ate_2d': []} for name in names},
    }


def update_stats(stats: dict, gt_boxes: list[dict], pred_boxes: list[dict], matches, unmatched_pred: list[int]) -> None:
    stats['frames'] += 1
    stats['gt'] += len(gt_boxes)
    stats['predictions'] += len(pred_boxes)
    stats['tp'] += len(matches)
    for gt in gt_boxes:
        name = distance_bin(float(np.linalg.norm(gt['center'][:2])))
        if name:
            stats['bins'][name]['gt'] += 1
    for pi in unmatched_pred:
        name = distance_bin(float(np.linalg.norm(pred_boxes[pi]['center'][:2])))
        if name:
            stats['bins'][name]['fp'] += 1
    for gi, pi, _ in matches:
        gt, prediction = gt_boxes[gi], pred_boxes[pi]
        delta = prediction['center'][:2] - gt['center'][:2]
        ate = float(np.linalg.norm(delta))
        aoe = abs((prediction['yaw'] - gt['yaw'] + np.pi) % (2 * np.pi) - np.pi)
        stats['ate_2d'].append(ate)
        stats['lon_abs'].append(abs(float(delta[0])))
        stats['lat_abs'].append(abs(float(delta[1])))
        stats['aoe_rad'].append(float(aoe))
        name = distance_bin(float(np.linalg.norm(gt['center'][:2])))
        if name:
            stats['bins'][name]['tp'] += 1
            stats['bins'][name]['ate_2d'].append(ate)


def summarize(stats: dict, score_threshold: float, match_distance: float, split: str) -> dict:
    tp, gt, predictions = stats['tp'], stats['gt'], stats['predictions']
    fn, fp = gt - tp, predictions - tp
    values = lambda key: np.asarray(stats[key], dtype=np.float64)
    result = {
        'split': split,
        'score_threshold': score_threshold,
        'match_distance_m': match_distance,
        'frames': stats['frames'], 'gt': gt, 'predictions': predictions, 'tp': tp, 'fn': fn, 'fp': fp,
        'precision': float(tp / predictions) if predictions else 0.0,
        'recall': float(tp / gt) if gt else 0.0,
        'mota': float(1.0 - (fn + fp) / gt) if gt else 0.0,
        'mean_2d_ate_m': float(values('ate_2d').mean()) if tp else None,
        'p90_2d_ate_m': float(np.percentile(values('ate_2d'), 90)) if tp else None,
        'mean_longitudinal_abs_error_m': float(values('lon_abs').mean()) if tp else None,
        'mean_lateral_abs_error_m': float(values('lat_abs').mean()) if tp else None,
        'mean_aoe_deg': float(np.degrees(values('aoe_rad').mean())) if tp else None,
        'distance_bins': {},
    }
    for name, values_in_bin in stats['bins'].items():
        errors = np.asarray(values_in_bin['ate_2d'], dtype=np.float64)
        result['distance_bins'][name] = {
            'gt': values_in_bin['gt'], 'tp': values_in_bin['tp'], 'fp': values_in_bin['fp'],
            'mean_2d_ate_m': float(errors.mean()) if len(errors) else None,
            'p90_2d_ate_m': float(np.percentile(errors, 90)) if len(errors) else None,
        }
    return result


def write_prediction(writer: csv.writer, frame: int, status: str, box: dict,
                     gt: dict | None = None, case_id: str | None = None) -> None:
    row = [frame, status, box['class_name'], f"{box['score']:.6f}", *[f'{v:.6f}' for v in box['center']],
           *[f'{v:.6f}' for v in box['size']], f"{box['raw_yaw']:.6f}", *[f'{v:.6f}' for v in box['velocity']]]
    if gt is None:
        row += ['', '', '']
    else:
        row += [gt['token'], f"{gt['center'][0]:.6f}", f"{gt['center'][1]:.6f}"]
    if case_id is not None:
        row.insert(0, case_id)
    writer.writerow(row)
