#!/usr/bin/env python3
"""Evaluate one configuration-driven CRN scene with metrics and overlays."""

from __future__ import annotations

import argparse
import csv
import json
import re
from contextlib import ExitStack
from types import SimpleNamespace
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT / 'third_party' / 'mmdetection3d', PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
TRACKER_ROOT = PROJECT_ROOT / 'third_party'
if str(TRACKER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACKER_ROOT))

from config.scene_config import load_scene_config
from scripts.evaluation import metrics as metrics_utils


def load_runtime():
    import torch
    from torch.utils.data import DataLoader
    from datasets.nusc_det_dataset import NuscDatasetRadarDet, collate_fn
    from exps.det.CRN_scene_dynamic import CRNDynamicScene
    from mmdet3d.core import LiDARInstance3DBoxes
    return SimpleNamespace(torch=torch, DataLoader=DataLoader,
                           dataset_class=NuscDatasetRadarDet, collate_fn=collate_fn,
                           model_class=CRNDynamicScene, box_class=LiDARInstance3DBoxes)


def load_tracking():
    from TNsMultiTrackAdaptive import Measurement, Tracker, TrackerConfig, evaluate
    return SimpleNamespace(Measurement=Measurement, Tracker=Tracker,
                           TrackerConfig=TrackerConfig, evaluate=evaluate)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--score-threshold', type=float, default=None)
    parser.add_argument('--match-distance', type=float, default=None)
    parser.add_argument('--max-frames', type=int, default=None)
    parser.add_argument('--split', choices=('train', 'val', 'test', 'all'), default='test')
    parser.add_argument('--case-id', help='Evaluate only this case within the selected split.')
    parser.add_argument('--no-visualizations', action='store_true')
    tracking = parser.add_mutually_exclusive_group()
    tracking.add_argument('--tracking', action='store_true', default=False,
                          help='Also run the tracker; detection only by default.')
    tracking.add_argument('--no-tracking', dest='tracking', action='store_false',
                          help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def tracking_metrics_dict(report) -> dict:
    """Convert the tracker evaluation report into JSON-safe CRN metrics."""
    def number(value: float) -> float | None:
        if value is None:
            return None
        value = float(value)
        return value if np.isfinite(value) else None

    return {
        'frames': int(report.frames),
        'gt': int(report.gt_points),
        'tp': int(report.matched),
        'fp': int(report.false_positives),
        'fn': int(report.false_negatives),
        'id_switches': int(report.id_switches),
        'fragments': int(report.fragments),
        'track_count': int(report.track_count),
        'precision': number(report.precision),
        'recall': number(report.recall),
        'mota': number(report.mota),
        'rmse_2d_m': number(report.rmse),
        'mean_2d_ate_m': number(report.mean_error),
        'p90_2d_ate_m': number(report.p90_error),
        'p95_2d_ate_m': number(report.p95_error),
        'match_distance_m': number(report.gate),
        'includes_prior_states': True,
        'note': ('Tracking metrics use tracker [x,y] states after M/N confirmation; '
                 'prior states during CRN misses are included.'),
    }


def _new_tracker(tracking_ts: float, tracking):
    return tracking.Tracker(tracking.TrackerConfig(
        ts=tracking_ts,
        model_name='CTRV',
        gate_mode='adaptive',
        gate=1.5,
        gate_growth=0.5,
        gate_innovation_weight=2.0,
        max_gate=3.5,
    ))


def format_metric(value, percent=False):
    if value is None or not np.isfinite(value):
        return 'N/A'
    return ('%.2f%%' % (value * 100)) if percent else ('%.3f' % value)


def evaluation_options(scene, args):
    checkpoint = args.ckpt.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError('Checkpoint does not exist: %s' % checkpoint)
    evaluation = scene.raw['evaluation']
    score = float(evaluation['score_threshold'] if args.score_threshold is None else args.score_threshold)
    match = float(evaluation['match_distance_m'] if args.match_distance is None else args.match_distance)
    maximum = int(evaluation['max_frames'] if args.max_frames is None else args.max_frames)
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('--score-threshold must be finite and within [0, 1].')
    if not np.isfinite(match) or match <= 0:
        raise ValueError('--match-distance must be finite and positive.')
    if maximum == 0 or maximum < -1:
        raise ValueError('--max-frames must be -1 or a positive integer.')
    if args.case_id is not None and not re.fullmatch(r'[A-Za-z0-9_]+', args.case_id):
        raise ValueError('--case-id must contain only letters, digits and underscores.')
    run_name = args.split if args.case_id is None else f'{args.split}_{args.case_id}'
    output = (args.out_dir.expanduser().resolve() if args.out_dir is not None
              else scene.output_root / 'evaluation' / run_name)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Evaluation output is not an empty directory: %s. Use a new --out-dir.' % output)
    return dict(checkpoint=checkpoint, score=score, match=match, maximum=maximum,
                visualize=bool(evaluation['visualizations']) and not args.no_visualizations,
                output=output)


def prepared_case_id(info, scene_id):
    return str(info.get('case_id', info.get('scene_token', info.get('scene_name', scene_id))))


def main(argv=None, runtime=None, tracking_runtime=None):
    args = parse_args(argv)
    scene = load_scene_config(args.config)
    scene.validate_prepared()
    options = evaluation_options(scene, args)
    runtime = load_runtime() if runtime is None else runtime
    torch = runtime.torch
    DataLoader, NuscDatasetRadarDet = runtime.DataLoader, runtime.dataset_class
    collate_fn, LiDARInstance3DBoxes = runtime.collate_fn, runtime.box_class
    if not torch.cuda.is_available():
        raise RuntimeError('Scene evaluation requires a visible CUDA GPU.')
    tracking = ((load_tracking() if tracking_runtime is None else tracking_runtime)
                if args.tracking else None)
    checkpoint_path = options['checkpoint']
    score_threshold, match_distance = options['score'], options['match']
    max_frames, visualize = options['maximum'], options['visualize']
    output_dir = options['output']
    visual_dir = output_dir / 'visualizations'
    evaluation = scene.raw['evaluation']

    model = runtime.model_class(scene_config=str(scene.path), skip_scene_init=True,
                                batch_size_per_device=1)
    checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
    model.validate_checkpoint_radar_signal(checkpoint, purpose='evaluation')
    state_dict = checkpoint.get('state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.cuda().eval()

    dataset = NuscDatasetRadarDet(
        ida_aug_conf=model.ida_aug_conf,
        bda_aug_conf=model.bda_aug_conf,
        rda_aug_conf=model.rda_aug_conf,
        img_backbone_conf=model.backbone_img_conf,
        classes=model.class_names,
        data_root=model.data_root,
        info_paths=[str(scene.info_path_for(args.split))],
        is_train=False,
        img_conf=model.img_conf,
        load_interval=1,
        num_sweeps=model.num_sweeps,
        sweep_idxes=model.sweep_idxes,
        key_idxes=model.key_idxes,
        return_image=True,
        return_depth=model.return_depth,
        return_radar_pv=model.return_radar_pv,
        remove_z_axis=model.remove_z_axis,
        radar_pv_path=model.radar_pv_path,
        radar_pv_num_features=model.radar_pv_num_features,
        max_radar_points_pv=model.max_radar_points_pv,
        radar_signal_mean=model.radar_signal_mean,
        radar_signal_std=model.radar_signal_std,
    )
    if len(dataset) == 0:
        raise ValueError(
            f'The requested `{args.split}` split contains no prepared frames. '
            'Check inputs.cases split assignments and rerun prepare; refusing to emit empty metrics.')
    frame_indices = range(len(dataset))
    if args.case_id is not None:
        case_ids = [prepared_case_id(info, scene.scene_id) for info in dataset.infos]
        frame_indices = [i for i, case_id in enumerate(case_ids) if case_id == args.case_id]
        if not frame_indices:
            available = ', '.join(sorted(set(case_ids)))
            raise ValueError(
                f'Case {args.case_id!r} has no frames in split {args.split!r}. '
                f'Available cases in this split: {available}.')
    limit = len(frame_indices) if max_frames < 0 else min(max_frames, len(frame_indices))
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        sampler=frame_indices[:limit] if args.case_id is not None else None,
        num_workers=0,
        collate_fn=lambda batch: collate_fn(
            batch,
            is_return_image=True,
            is_return_depth=model.return_depth,
            is_return_radar_pv=model.return_radar_pv,
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if visualize:
        visual_dir.mkdir(parents=True, exist_ok=True)
    metrics_utils.DISTANCE_BINS = tuple(float(v) for v in evaluation['distance_bins_m'])
    stats = metrics_utils.empty_stats()
    scope = f'{scene.scene_id} {args.split} split'
    if args.case_id is not None:
        scope += f' case={args.case_id}'
    split_label = f'{scope} ({limit}/{len(frame_indices)} frames)'
    csv_path = output_dir / 'detections.csv'
    csv_tp_path = output_dir / 'detections_tp.csv'
    tracking_csv_path = output_dir / 'tracking_states.csv'
    tracking_header = ['frame', 'timestamp_s', 'track_id', 'x', 'y', 'state_type']
    prediction_header = [
        'case_id', 'frame', 'status', 'class_name', 'score', 'x', 'y', 'z', 'l', 'w', 'h',
        'yaw_raw', 'vx', 'vy', 'gt_id', 'gt_x', 'gt_y',
    ]
    tracking_header = ['case_id', *tracking_header]
    tracking_ts = float(scene.raw.get('timestamp_step_us', 100000)) / 1_000_000.0
    tracker = _new_tracker(tracking_ts, tracking) if tracking is not None else None
    first_timestamp_us: int | None = None
    sequence_start_us: int | None = None
    active_case_id: str | None = None
    tracking_estimates: dict[float, dict[int, np.ndarray]] = {}
    tracking_truth: dict[float, list[tuple[str, np.ndarray]]] = {}

    print(f'[Scene evaluation] config: {scene.path}')
    print(f'[Scene evaluation] checkpoint: {checkpoint_path}')
    print(f'[Scene evaluation] {split_label}; score={score_threshold}; match={match_distance} m')
    with ExitStack() as files:
        all_file = files.enter_context(csv_path.open('w', newline='', encoding='utf-8'))
        tp_file = files.enter_context(csv_tp_path.open('w', newline='', encoding='utf-8'))
        all_writer, tp_writer = csv.writer(all_file), csv.writer(tp_file)
        all_writer.writerow(prediction_header)
        tp_writer.writerow(prediction_header)
        if tracking is not None:
            tracking_file = files.enter_context(tracking_csv_path.open('w', newline='', encoding='utf-8'))
            tracking_writer = csv.writer(tracking_file)
            tracking_writer.writerow(tracking_header)
        for index, batch in enumerate(loader):
            if index >= limit:
                break
            sweep_imgs, mats, _, _, _, _, _, pts_pv = batch
            sweep_imgs = sweep_imgs.cuda(non_blocking=True).half()
            pts_pv = pts_pv.cuda(non_blocking=True).float()
            mats = {key: value.cuda(non_blocking=True).float() for key, value in mats.items()}
            info = dataset.infos[frame_indices[index]]
            case_id = prepared_case_id(info, scene.scene_id)
            if active_case_id is None:
                active_case_id = case_id
            elif case_id != active_case_id:
                # A separate capture case is a separate sequence. Never let a
                # prior case's tracks or initializer window leak into the next.
                tracker = _new_tracker(tracking_ts, tracking) if tracking is not None else None
                sequence_start_us = None
                active_case_id = case_id
            with torch.no_grad(), torch.cuda.amp.autocast():
                predictions, _ = model.model(
                    sweep_imgs, mats, sweep_ptss=pts_pv, is_train=True)
            torch.cuda.synchronize()
            metadata = info.copy()
            metadata['box_type_3d'] = LiDARInstance3DBoxes
            boxes3d, scores, labels = model.model.get_bboxes(predictions, [metadata])[0]
            raw_boxes = boxes3d.tensor.detach().cpu().numpy()
            decoded_corners = boxes3d.corners.detach().cpu().numpy()
            scores = scores.detach().cpu().numpy()
            labels = labels.detach().cpu().numpy()
            if not all(np.isfinite(value).all() for value in (raw_boxes, decoded_corners, scores, labels)):
                raise RuntimeError('Decoded predictions contain NaN or Inf.')
            predictions_kept = [
                metrics_utils.prediction_box(box, corners, score, label, model.class_names)
                for box, corners, score, label in zip(raw_boxes, decoded_corners, scores, labels)
                if float(score) >= score_threshold
            ]
            frame = int(info.get('frame_id', index))
            timestamp_us = int(info['timestamp'])
            if first_timestamp_us is None:
                first_timestamp_us = timestamp_us
            if sequence_start_us is None:
                sequence_start_us = timestamp_us
            # Tracker time is local to this case; metric keys remain globally
            # ordered and unique across all cases in the evaluated split.
            sequence_timestamp_s = (timestamp_us - sequence_start_us) / 1_000_000.0
            evaluation_timestamp_s = (timestamp_us - first_timestamp_us) / 1_000_000.0
            gt_boxes = [metrics_utils.gt_box(annotation) for annotation in info['ann_infos']]
            if tracking is not None:
                measurements = [
                    tracking.Measurement(sequence_timestamp_s, prediction['center'][:2],
                                confidence=prediction['score'])
                    for prediction in predictions_kept
                ]
                tracker.update(measurements, sequence_timestamp_s)
                tracking_states = tracker.snapshot_all(sequence_timestamp_s)
                tracking_estimates[evaluation_timestamp_s] = {
                    track_id: state.value[:2].copy()
                    for track_id, state in tracking_states.items()
                }
                for track_id, state in sorted(tracking_states.items()):
                    tracking_writer.writerow([
                        case_id, frame, f'{sequence_timestamp_s:.6f}', track_id,
                        f'{state.value[0]:.6f}', f'{state.value[1]:.6f}', state.category.value,
                    ])
                tracking_truth[evaluation_timestamp_s] = [
                    (str(gt['token']), gt['center'][:2].copy()) for gt in gt_boxes
                ]
            matches, unmatched_gt, unmatched_pred = metrics_utils.match_bev(
                gt_boxes, predictions_kept, match_distance)
            match_for_prediction = {prediction_index: gt_index
                                    for gt_index, prediction_index, _ in matches}
            metrics_utils.update_stats(stats, gt_boxes, predictions_kept, matches, unmatched_pred)

            for prediction_index, prediction in enumerate(predictions_kept):
                gt = (gt_boxes[match_for_prediction[prediction_index]]
                      if prediction_index in match_for_prediction else None)
                status = 'TP' if gt is not None else 'FP'
                metrics_utils.write_prediction(all_writer, frame, status, prediction, gt, case_id=case_id)
                if gt is not None:
                    metrics_utils.write_prediction(tp_writer, frame, status, prediction, gt,
                                                   case_id=case_id)

            if visualize:
                camera = info['cam_infos']['CAM_FRONT']
                image_path = Path(model.data_root) / camera['filename']
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f'Cannot read image: {image_path}')
                world_to_camera = metrics_utils.camera_world_to_standard(camera)
                intrinsic = np.asarray(camera['calibrated_sensor']['camera_intrinsic'], dtype=np.float64)
                for gt in gt_boxes:
                    corners = metrics_utils.make_corners(*gt['size'], gt['center'], gt['yaw'])
                    pixels, valid = metrics_utils.project_corners(corners, world_to_camera, intrinsic)
                    metrics_utils.draw_box(image, pixels, valid, (0, 0, 255), 'GT')
                for prediction_index, prediction in enumerate(predictions_kept):
                    pixels, valid = metrics_utils.project_corners(
                        prediction['corners'], world_to_camera, intrinsic)
                    matched = prediction_index in match_for_prediction
                    color, status = ((0, 210, 0), 'TP') if matched else ((255, 0, 255), 'FP')
                    metrics_utils.draw_box(
                        image, pixels, valid, color, f'{status} {prediction["score"]:.2f}')
                cv2.rectangle(image, (20, 20), (900, 98), (20, 20, 20), thickness=-1)
                cv2.putText(
                    image,
                    f'{case_id} | frame {frame} | GT red / TP green / FP magenta',
                    (35, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    image,
                    f'GT={len(gt_boxes)}  TP={len(matches)}  FN={len(unmatched_gt)}  FP={len(unmatched_pred)}',
                    (35, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (230, 230, 230), 2, cv2.LINE_AA)
                if not cv2.imwrite(
                        str(visual_dir / f'{case_id}_frame_{frame:06d}.jpg'), image,
                        [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise OSError('Failed to write evaluation visualization.')

            if (index + 1) % 10 == 0 or index + 1 == limit:
                print(f'[Scene evaluation] processed {index + 1}/{limit}')

    metrics = metrics_utils.summarize(stats, score_threshold, match_distance, split_label)
    metrics['scene_config'] = str(scene.path)
    metrics['checkpoint'] = str(checkpoint_path)
    if args.case_id is not None:
        metrics['case_id'] = args.case_id
    metrics['metric_type'] = 'detection'
    metrics['mota_note'] = 'Historical detection field: 1-(FN+FP)/GT, no ID-switch term; GT=0 uses legacy 0.'
    metrics_path = output_dir / 'metrics.json'
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('\n[Scene evaluation] detection complete')
    print(
        f"frames={metrics['frames']} | GT={metrics['gt']} | Pred={metrics['predictions']} | "
        f"TP={metrics['tp']} | FN={metrics['fn']} | FP={metrics['fp']}")
    print('Detection legacy mota=%s | Mean 2D ATE=%s m | P90=%s m' %
          (format_metric(metrics['mota'], percent=True), format_metric(metrics['mean_2d_ate_m']),
           format_metric(metrics['p90_2d_ate_m'])))
    if tracking is not None:
        tracking_report = tracking.evaluate(tracking_estimates, tracking_truth, gate=match_distance)
        tracking_metrics = tracking_metrics_dict(tracking_report)
        tracking_metrics['metric_type'] = 'tracking'
        tracking_metrics_path = output_dir / 'tracking_metrics.json'
        tracking_metrics_path.write_text(
            json.dumps(tracking_metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print('[Scene evaluation] tracking states: %s' % tracking_csv_path)
        print('Tracking MOTA=%s | P90=%s m | ID switches=%s | %s' %
              (format_metric(tracking_metrics['mota'], percent=True),
               format_metric(tracking_metrics['p90_2d_ate_m']),
               tracking_metrics['id_switches'], tracking_metrics_path))
    else:
        print('[Scene evaluation] tracking disabled; no tracker results generated.')
    if metrics['predictions'] == 0:
        print(
            '[Warning] No predictions passed the score threshold. '
            'Check metrics/score threshold and confirm the checkpoint and scene config match.')
    print(f'[Scene evaluation] outputs: {output_dir}')


if __name__ == '__main__':
    main()
