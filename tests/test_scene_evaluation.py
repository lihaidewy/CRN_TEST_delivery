"""CPU evaluation wiring and frozen-metric equivalence; model/CUDA are mocked."""
import ast
import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluation import eval_scene as evaluation
from scripts.evaluation import metrics


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def cuda(self, **kwargs): return self
    def half(self): return self
    def float(self): return self
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.checkpoint = self.root / 'last.ckpt'
        self.checkpoint.touch()
        self.scene = SimpleNamespace(
            path=self.root / 'scene.json', scene_id='synthetic', output_root=self.root / 'outputs',
            validate_prepared=Mock(), info_path_for=lambda split: self.root / (split + '.pkl'),
            raw=dict(evaluation=dict(score_threshold=.5, match_distance_m=2., max_frames=-1,
                                     visualizations=False, distance_bins_m=[0., 50., 100.]),
                     timestamp_step_us=100000))

    def info(self, frame, case='case1', gt=True):
        image = self.root / ('%s_%s.png' % (case, frame))
        cv2.imwrite(str(image), np.zeros((64, 96, 3), np.uint8))
        return dict(frame_id=frame, timestamp=1700000000000000 + frame * 100000,
                    case_id=case, ann_infos=([dict(token=case + '_car', translation=[10., 0., .75],
                                                 size=[2., 4., 1.5], rotation=[1., 0., 0., 0.])] if gt else []),
                    cam_infos={'CAM_FRONT': {'filename': str(image), 'calibrated_sensor': {
                        'translation': [0., 0., 0.], 'rotation': [1., 0., 0., 0.],
                        'camera_intrinsic': [[30., 0., 48.], [0., 30., 32.], [0., 0., 1.]]}}})

    def runtime(self, infos, detections):
        class Dataset:
            def __init__(self, **kwargs):
                self.infos = infos
            def __len__(self): return len(self.infos)
        class Network:
            index = 0
            def __call__(self, *args, **kwargs):
                result = detections[self.index]
                self.index += 1
                return result, None
            def get_bboxes(self, predictions, metadata):
                raw = np.asarray([[x, y, 0., 4., 2., 1.5, 0., 0., 0.] for x, y, score in predictions]).reshape(-1, 9)
                corners = np.asarray([metrics.make_corners(4., 2., 1.5, np.array([x, y, .75]), 0.)
                                      for x, y, _ in predictions]).reshape(-1, 8, 3)
                boxes = SimpleNamespace(tensor=Tensor(raw), corners=Tensor(corners))
                return [(boxes, Tensor([s for _, _, s in predictions]), Tensor(np.zeros(len(predictions), int)))]
        network = Network()
        model = SimpleNamespace(
            ida_aug_conf={}, bda_aug_conf={}, rda_aug_conf={}, backbone_img_conf={},
            class_names=['car'], data_root=str(self.root), img_conf={}, num_sweeps=1,
            sweep_idxes=[], key_idxes=[], return_depth=True, return_radar_pv=True,
            remove_z_axis=False, radar_pv_path='radar_pv_filter', radar_pv_num_features=7,
            max_radar_points_pv=1536, radar_signal_mean=0., radar_signal_std=1., model=network,
            validate_checkpoint_radar_signal=Mock(), load_state_dict=Mock())
        model.cuda = lambda: model
        model.eval = lambda: model
        batch = (Tensor(np.ones((1, 1))), {'intrin_mats': Tensor(np.eye(4))}, None,
                 None, None, None, None, Tensor(np.ones((1, 1, 5))))
        torch = SimpleNamespace(load=Mock(return_value={'state_dict': {'weight': 1}}),
                                no_grad=contextlib.nullcontext,
                                cuda=SimpleNamespace(is_available=lambda: True, synchronize=Mock(),
                                                     amp=SimpleNamespace(autocast=contextlib.nullcontext)))
        return SimpleNamespace(torch=torch, dataset_class=Dataset,
                               DataLoader=lambda dataset, sampler=None, **kwargs: [
                                   batch for _ in (dataset.infos if sampler is None else sampler)],
                               collate_fn=lambda *a, **k: None, model_class=Mock(return_value=model),
                               box_class=object, model=model, network=network)

    def tracking(self):
        instances = []
        def tracker(config):
            item = SimpleNamespace(update=Mock(), snapshot_all=lambda timestamp: {})
            instances.append(item)
            return item
        def report(estimates, truth, gate):
            gt = sum(len(rows) for rows in truth.values())
            return SimpleNamespace(frames=len(truth), gt_points=gt, matched=0,
                                   false_positives=0, false_negatives=gt, id_switches=0,
                                   fragments=0, track_count=0, precision=0., recall=0.,
                                   mota=0. if gt else float('nan'), rmse=float('nan'),
                                   mean_error=None, p90_error=float('nan'), p95_error=float('nan'), gate=gate)
        return SimpleNamespace(Tracker=Mock(side_effect=tracker), TrackerConfig=lambda **kwargs: kwargs,
                               Measurement=lambda *args, **kwargs: (args, kwargs),
                               evaluate=Mock(side_effect=report), instances=instances)

    def run_eval(self, infos, detections, extra=(), tracking=None, output=None):
        output = output or self.root / 'evaluation'
        runtime = self.runtime(infos, detections)
        args = ['--config', str(self.scene.path), '--ckpt', str(self.checkpoint), '--out-dir', str(output)] + list(extra)
        with patch.object(evaluation, 'load_scene_config', return_value=self.scene), \
                contextlib.redirect_stdout(io.StringIO()):
            evaluation.main(args, runtime=runtime, tracking_runtime=tracking)
        return json.loads((output / 'metrics.json').read_text()), runtime

    def test_default_detection_only_counts_and_never_loads_tracker(self):
        with patch.object(evaluation, 'load_tracking', side_effect=AssertionError('must not import tracker')):
            result, runtime = self.run_eval([self.info(1), self.info(2)], [[(10.1, 0., .9)], []])
        self.assertEqual((result['frames'], result['tp'], result['fp'], result['fn']), (2, 1, 0, 1))
        self.assertAlmostEqual(result['mean_2d_ate_m'], .1)
        self.assertEqual(result['metric_type'], 'detection')
        self.assertFalse((self.root / 'evaluation/tracking_metrics.json').exists())
        self.assertFalse((self.root / 'evaluation/tracking_states.csv').exists())
        runtime.model.load_state_dict.assert_called_once_with({'weight': 1}, strict=True)
        self.assertTrue(runtime.model_class.call_args.kwargs['skip_scene_init'])
        self.assertEqual(runtime.model_class.call_args.kwargs['scene_config'], str(self.scene.path))

    def test_explicit_tracking_and_null_errors_are_safe(self):
        tracking = self.tracking()
        self.run_eval([self.info(1)], [[]], ['--tracking'], tracking=tracking)
        result = json.loads((self.root / 'evaluation/tracking_metrics.json').read_text())
        self.assertEqual(result['metric_type'], 'tracking')
        self.assertIsNone(result['p90_2d_ate_m'])
        self.assertIsNone(result['mean_2d_ate_m'])
        self.assertTrue((self.root / 'evaluation/tracking_states.csv').exists())

    def test_real_tracker_empty_measurements_without_cuda(self):
        tracking = evaluation.load_tracking()
        result, _ = self.run_eval([self.info(1), self.info(2)], [[], []], ['--tracking'], tracking=tracking)
        report = json.loads((self.root / 'evaluation/tracking_metrics.json').read_text())
        self.assertEqual(report['fn'], 2)
        self.assertEqual(report['tp'], 0)
        self.assertIsNone(report['p90_2d_ate_m'])

    def test_real_zero_gt_tracking_report_serializes_null(self):
        tracking = evaluation.load_tracking()
        report = tracking.evaluate({}, {0.: []}, gate=2.)
        result = evaluation.tracking_metrics_dict(report)
        self.assertIsNone(result['mota'])
        json.dumps(result, allow_nan=False)

    def test_zero_gt_and_zero_predictions_do_not_format_none(self):
        result, _ = self.run_eval([self.info(1, gt=False)], [[]], ['--tracking'], tracking=self.tracking())
        tracking = json.loads((self.root / 'evaluation/tracking_metrics.json').read_text())
        self.assertIsNone(tracking['mota'])
        self.assertIsNone(result['p90_2d_ate_m'])

    def test_all_predictions_below_threshold_are_valid_zero_prediction_output(self):
        result, _ = self.run_eval([self.info(1)], [[(10., 0., .1)]], ['--no-tracking'])
        self.assertEqual((result['predictions'], result['fn']), (0, 1))
        self.assertIsNone(result['mean_2d_ate_m'])
        with (self.root / 'evaluation/detections_tp.csv').open() as handle:
            self.assertEqual(len(list(csv.reader(handle))), 1)

    def test_threshold_boundary_and_csv_schema_are_preserved(self):
        result, _ = self.run_eval([self.info(1)], [[(10., 0., .5)]], ['--no-tracking'])
        self.assertEqual(result['tp'], 1)
        with (self.root / 'evaluation/detections.csv').open() as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0][:3], ['case_id', 'frame', 'status'])
        self.assertEqual(rows[1][:3], ['case1', '1', 'TP'])

    def test_max_frames_limits_the_inference_count(self):
        result, runtime = self.run_eval([self.info(1), self.info(2)], [[], []],
                                        ['--no-tracking', '--max-frames', '1'])
        self.assertEqual(result['frames'], 1)
        self.assertEqual(runtime.network.index, 1)

    def test_case_filter_uses_only_requested_case_for_inference_and_output(self):
        infos = [self.info(1, 'case1', gt=False), self.info(2, 'case2'),
                 self.info(3, 'case3', gt=False), self.info(4, 'case2')]
        self.scene.raw['evaluation']['visualizations'] = True
        result, runtime = self.run_eval(infos, [[(10., 0., .8)], [(10., 0., .9)]],
                                        ['--split', 'test', '--case-id', 'case2'])
        self.assertEqual((result['case_id'], result['frames'], result['gt'], result['tp']),
                         ('case2', 2, 2, 2))
        self.assertEqual(runtime.network.index, 2)
        with (self.root / 'evaluation/detections.csv').open() as handle:
            self.assertEqual([(row['case_id'], row['frame']) for row in csv.DictReader(handle)],
                             [('case2', '2'), ('case2', '4')])
        self.assertEqual(sorted(p.name for p in (self.root / 'evaluation/visualizations').iterdir()),
                         ['case2_frame_000002.jpg', 'case2_frame_000004.jpg'])

    def test_case_filter_runs_before_frame_limit(self):
        infos = [self.info(1, 'case1', gt=False), self.info(2, 'case2'), self.info(3, 'case2')]
        result, runtime = self.run_eval(infos, [[(10., 0., .9)]],
                                        ['--split', 'train', '--case-id', 'case2', '--max-frames', '1'])
        self.assertEqual((result['frames'], result['gt'], result['tp']), (1, 1, 1))
        self.assertEqual(runtime.network.index, 1)

    def test_case_filter_rejects_case_absent_from_split_without_output(self):
        with self.assertRaisesRegex(ValueError, "Case 'case3' has no frames.*case1"):
            self.run_eval([self.info(1, 'case1')], [], ['--case-id', 'case3'])
        self.assertFalse((self.root / 'evaluation').exists())

    def test_case_filter_uses_separate_default_output_directory(self):
        args = evaluation.parse_args(['--config', str(self.scene.path), '--ckpt', str(self.checkpoint),
                                      '--split', 'test', '--case-id', 'case3'])
        self.assertEqual(evaluation.evaluation_options(self.scene, args)['output'],
                         self.scene.output_root / 'evaluation/test_case3')

    def test_switching_cases_resets_tracker(self):
        tracking = self.tracking()
        self.run_eval([self.info(1, 'case1'), self.info(2, 'case2')], [[], []], ['--tracking'], tracking=tracking)
        self.assertEqual(tracking.Tracker.call_count, 2)
        self.assertEqual(len(tracking.evaluate.call_args.args[1]), 2)

    def test_cli_overrides_score_and_visualizations(self):
        self.scene.raw['evaluation']['visualizations'] = True
        result, _ = self.run_eval([self.info(1)], [[(10., 0., .6)]],
                                  ['--no-tracking', '--score-threshold', '.7', '--no-visualizations'])
        self.assertEqual(result['score_threshold'], .7)
        self.assertEqual(result['predictions'], 0)
        self.assertFalse((self.root / 'evaluation/visualizations').exists())

    def test_visualization_is_written(self):
        self.scene.raw['evaluation']['visualizations'] = True
        self.run_eval([self.info(1)], [[(10., 0., .9)]], ['--no-tracking'])
        self.assertTrue((self.root / 'evaluation/visualizations/case1_frame_000001.jpg').is_file())

    def test_visualization_write_failure_does_not_claim_completion(self):
        self.scene.raw['evaluation']['visualizations'] = True
        info = self.info(1)
        with patch.object(evaluation.cv2, 'imwrite', return_value=False), self.assertRaises(OSError):
            self.run_eval([info], [[]], ['--no-tracking'])
        self.assertFalse((self.root / 'evaluation/metrics.json').exists())

    def test_empty_split_fails_without_metrics(self):
        with self.assertRaisesRegex(ValueError, 'no prepared frames'):
            self.run_eval([], [], ['--no-tracking'])
        self.assertFalse((self.root / 'evaluation/metrics.json').exists())

    def test_nonfinite_decoded_output_fails(self):
        with self.assertRaisesRegex(RuntimeError, 'NaN or Inf'):
            self.run_eval([self.info(1)], [[(10., 0., float('nan'))]], ['--no-tracking'])

    def test_existing_output_is_not_overwritten(self):
        output = self.root / 'evaluation'
        output.mkdir()
        sentinel = output / 'metrics.json'
        sentinel.write_text('keep')
        with self.assertRaises(FileExistsError):
            self.run_eval([self.info(1)], [[]], ['--no-tracking'])
        self.assertEqual(sentinel.read_text(), 'keep')

    def test_options_reject_missing_checkpoint_and_invalid_thresholds(self):
        args = evaluation.parse_args(['--config', str(self.scene.path), '--ckpt', str(self.root)])
        with self.assertRaises(FileNotFoundError): evaluation.evaluation_options(self.scene, args)
        for flags in (['--score-threshold', 'nan'], ['--score-threshold', '2'],
                      ['--match-distance', '0'], ['--max-frames', '0']):
            args = evaluation.parse_args(['--config', str(self.scene.path), '--ckpt', str(self.checkpoint)] + flags)
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                evaluation.evaluation_options(self.scene, args)

    def test_help_does_not_import_torch_or_legacy_s3_evaluator(self):
        code = "import sys; from scripts.evaluation import eval_scene; assert 'torch' not in sys.modules; assert 'scripts.evaluation.eval_s3' not in sys.modules; assert 'TNsMultiTrackAdaptive' not in sys.modules; eval_scene.parse_args(['--help'])"
        result = subprocess.run([sys.executable, '-c', code], cwd=str(ROOT),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_tracking_is_opt_in_and_conflicting_flags_are_rejected(self):
        args = ['--config', str(self.scene.path), '--ckpt', str(self.checkpoint)]
        self.assertFalse(evaluation.parse_args(args).tracking)
        self.assertTrue(evaluation.parse_args(args + ['--tracking']).tracking)
        self.assertFalse(evaluation.parse_args(args + ['--no-tracking']).tracking)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluation.parse_args(args + ['--tracking', '--no-tracking'])


class MetricRegressionTests(unittest.TestCase):
    def reference(self):
        snapshot = json.loads((ROOT / 'tests/fixtures/detection_metrics_before_cleanup.json').read_text())
        functions = [ast.parse(source).body[0] for source in snapshot['functions'].values()]
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        tree = ast.fix_missing_locations(ast.Module(body=[future] + functions, type_ignores=[]))
        namespace = dict(np=np, cv2=cv2, csv=csv, Quaternion=Quaternion,
                         DISTANCE_BINS=tuple(snapshot['constants']['DISTANCE_BINS']),
                         BOX_EDGES=tuple(tuple(edge) for edge in snapshot['constants']['BOX_EDGES']))
        exec(compile(tree, '<legacy-metrics>', 'exec'), namespace)
        return namespace

    def test_shared_functions_match_frozen_source_ast(self):
        snapshot = json.loads((ROOT / 'tests/fixtures/detection_metrics_before_cleanup.json').read_text())
        old = [ast.parse(source).body[0] for source in snapshot['functions'].values()]
        new = ast.parse((ROOT / 'scripts/evaluation/metrics.py').read_text())
        functions = {n.name: ast.dump(n, include_attributes=False) for n in new.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual({node.name for node in old}, set(functions))
        for node in old:
            self.assertEqual(ast.dump(node, include_attributes=False), functions[node.name])

    def test_random_matching_stats_and_csv_equal_legacy(self):
        reference = self.reference()
        metrics.DISTANCE_BINS = reference['DISTANCE_BINS']
        rng = np.random.RandomState(7)
        for ng, npred in ((0, 0), (1, 0), (0, 3), (10, 15), (40, 50)):
            gt = [dict(center=np.array([rng.uniform(0, 240), rng.uniform(-5, 5), .75]),
                       yaw=0., token=str(i)) for i in range(ng)]
            predictions = [dict(center=np.array([rng.uniform(0, 240), rng.uniform(-5, 5), .75]),
                                yaw=.1, token=str(i)) for i in range(npred)]
            if gt and predictions: predictions[0]['center'] = gt[0]['center'] + [.1, .2, 0.]
            match = metrics.match_bev(gt, predictions, 2.)
            self.assertEqual(match, reference['match_bev'](gt, predictions, 2.))
            before, after = reference['empty_stats'](), metrics.empty_stats()
            reference['update_stats'](before, gt, predictions, match[0], match[2])
            metrics.update_stats(after, gt, predictions, match[0], match[2])
            self.assertEqual(reference['summarize'](before, .5, 2., 'test'), metrics.summarize(after, .5, 2., 'test'))
        box = metrics.prediction_box(np.array([1., 2., 0., 4., 2., 1.5, 0., .1, .2]),
                                     np.zeros((8, 3)), .75, 0, ['car'])
        old, new = io.StringIO(), io.StringIO()
        reference['write_prediction'](csv.writer(old), 12, 'FP', box, case_id='case1')
        metrics.write_prediction(csv.writer(new), 12, 'FP', box, case_id='case1')
        self.assertEqual(old.getvalue(), new.getvalue())


if __name__ == '__main__':
    unittest.main()
