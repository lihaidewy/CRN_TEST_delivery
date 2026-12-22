"""CPU tests with temporary data only; no real datasets, Torch or CUDA required."""
import ast
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from config.scene_config import SceneConfig
from scripts.data.frame_selection import discover_camera_frames, select_camera_frames, FRAME_SELECTION_POLICY
from scripts.data import scene_preprocess_interface as prepare
from scripts.data import preview_scene_projection as preview


class CameraFirstTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images, self.jsons = self.root / 'images', self.root / 'jsons'
        self.images.mkdir()
        self.jsons.mkdir()

    def touch_frame(self, frame, image=True, annotation=True, template='{frame}'):
        if image:
            (self.images / (template.format(frame=frame) + '.png')).touch()
        if annotation:
            (self.jsons / (template.format(frame=frame) + '.json')).write_text('{}')

    def test_json_first_sparse_frames_and_orphans(self):
        for frame in (253, 254, 255):
            self.touch_frame(frame)
        self.touch_frame(256, image=False)
        self.touch_frame(999, annotation=False)
        inventory = discover_camera_frames(self.images, self.jsons, '{frame}.png', '{frame}.json')
        self.assertEqual(inventory.frames, (253, 254, 255))
        self.assertEqual(inventory.missing_images, (256,))
        with contextlib.redirect_stdout(io.StringIO()):
            frames = prepare._paired_raw_frames({112: [], 999: []}, self.images, self.jsons,
                                                 '{frame}.png', '{frame}.json', 100)
        self.assertEqual(frames, [153, 154, 155])

    def test_padding_and_prefix(self):
        self.touch_frame(12, template='frame_{frame:06d}')
        inventory = discover_camera_frames(self.images, self.jsons, 'frame_{frame:06d}.png',
                                           'frame_{frame:06d}.json')
        self.assertEqual(inventory.frames, (12,))
        self.assertFalse(discover_camera_frames(self.images, self.jsons,
                                               '{frame}.png', '{frame}.json').frames)

    def test_seeded_random_sample_and_explicit_without_radar(self):
        for frame in range(20):
            self.touch_frame(frame)
        inventory = discover_camera_frames(self.images, self.jsons, '{frame}.png', '{frame}.json')
        self.assertEqual(select_camera_frames(inventory, seed=7), select_camera_frames(inventory, seed=7))
        self.assertEqual(len(select_camera_frames(inventory, limit=5)), 5)
        self.assertEqual(select_camera_frames(inventory, text='12,13'), [12, 13])
        with self.assertRaises(FileNotFoundError):
            select_camera_frames(inventory, text='99')

    def test_empty_candidates_and_invalid_templates(self):
        inventory = discover_camera_frames(self.images, self.jsons, '{frame}.png', '{frame}.json')
        with self.assertRaises(FileNotFoundError):
            select_camera_frames(inventory)
        for template in ('../{frame}.json', '/tmp/{frame}.json', '{other}.json', '{frame}{frame}.json'):
            with self.subTest(template=template), self.assertRaises(ValueError):
                discover_camera_frames(self.images, self.jsons, '{frame}.png', template)

    def test_readonly_cli_has_no_interactive_init(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            prepare.build_parser().parse_args(['init', '--interactive', '--output', 'unused.json'])


class PreprocessingIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.template = json.loads((ROOT / 'configs/scene_multicase_within_case_template.json').read_text())
        camera = self.template['calibration']['camera']
        camera.update(image_width=320, image_height=180,
                      intrinsics={'fx': 200., 'fy': 200., 'cx': 160., 'cy': 90.})
        self.template['model']['input_size_hw'] = [64, 128]
        self.template['model']['image_augmentation']['resize_lim'] = [1.0, 1.0]

    def case(self, name, mode, empty=False):
        folder = self.root / name
        images, annotations = folder / 'images', folder / 'jsons'
        images.mkdir(parents=True)
        annotations.mkdir()
        camera = self.template['calibration']['camera']
        payload = {'intrinsics': camera['intrinsics'],
                   'extrinsics_matrix_4x4': camera['world_to_camera_4x4'],
                   'objects': [{'token': 'car1', 'category': 'car', 'translation': [50., 0., -30.],
                                'size': [4., 2., 1.5], 'rotation': 0., 'visibility': 'full'}]}
        for frame in (112, 113, 114):
            self.assertTrue(cv2.imwrite(str(images / f'{frame}.png'), np.zeros((180, 320, 3), np.uint8)))
            (annotations / f'{frame}.json').write_text(json.dumps(payload))
        (annotations / '115.json').write_text(json.dumps(payload))  # No image.
        csv_path = folder / 'radar.csv'
        header = 'Frame,X,Y,Speed\n' if mode == 'with_xy' else 'Frame,Range,Angle,Speed\n'
        rows = '12,50,0,1\n999,50,0,1\n' if not empty else ''
        csv_path.write_text(header + rows)
        return dict(case_id=name, split='within_case', radar_csv=str(csv_path),
                    image_dir=str(images), annotation_dir=str(annotations), frame_id_offset=100)

    def scene(self, mode, multi=False, empty=False):
        raw = copy.deepcopy(self.template)
        raw['scene_id'] = 'synthetic_camera_first'
        raw['inputs']['radar_coordinate_mode'] = mode
        case1 = self.case('case1', mode, empty)
        if multi:
            raw['inputs']['cases'] = [case1, self.case('case2', mode, True)]
        else:
            del raw['inputs']['cases']
            raw['inputs'].update({key: value for key, value in case1.items() if key not in ('case_id', 'split')})
            raw['dataset_split'] = {'strategy': 'none'}
        raw['output'].update(data_root=str(self.root / 'prepared'), info_pkl_name='infos_all.pkl',
                             output_root=str(self.root / 'outputs'))
        path = self.root / 'scene.json'
        path.write_text(json.dumps(raw))
        return SceneConfig(raw, path)

    def test_single_modes_dry_run_real_outputs_and_empty_radar(self):
        for mode in ('with_xy', 'without_xy'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                self.root = Path(temp)
                scene = self.scene(mode)
                with contextlib.redirect_stdout(io.StringIO()):
                    scene.validate_raw_inputs()
                    prepare.prepare(scene.raw, scene.base_dir, 'symlink', True, 2)
                    self.assertFalse(scene.data_root.exists())
                    prepare.prepare(scene.raw, scene.base_dir, 'symlink', False, None)
                    scene.validate_prepared()
                with scene.info_path.open('rb') as stream:
                    infos = pickle.load(stream)
                self.assertEqual([row['frame_id'] for row in infos], [112, 113, 114])
                self.assertEqual([len(row['ann_infos']) for row in infos], [1, 1, 1])
                manifest_path = scene.data_root / f'{scene.scene_id}_prepare_manifest.json'
                manifest = json.loads(manifest_path.read_text())
                self.assertEqual([row['radar_raw'] for row in manifest['prepared_frames']], [1, 0, 0])
                self.assertEqual(manifest['frame_selection_policy'], FRAME_SELECTION_POLICY)
                key = infos[1]['sample_token']
                for relative, columns in ((f'samples/RADAR_FRONT/radar_{key}.pcd.bin', 18),
                                          (f'radar_bev_filter/radar_{key}.pcd.bin', 7),
                                          (f'radar_pv_filter/{key}.png.bin', 7),
                                          (f'depth_gt/{key}.png.bin', 3)):
                    values = np.fromfile(scene.data_root / relative, dtype=np.float32).reshape(-1, columns)
                    self.assertEqual(values.shape, (0, columns))
                self.assertTrue((scene.data_root / infos[1]['cam_infos']['CAM_FRONT']['filename']).is_symlink())
                del manifest['frame_selection_policy']
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'JSON-first'):
                    scene.validate_prepared()

    def test_multicase_header_only_and_chronological_split(self):
        scene = self.scene('with_xy', multi=True)
        with contextlib.redirect_stdout(io.StringIO()):
            scene.validate_raw_inputs()
            prepare.prepare(scene.raw, scene.base_dir, 'symlink', True, 2)
            self.assertFalse(scene.data_root.exists())
            prepare.prepare(scene.raw, scene.base_dir, 'symlink', False, None)
            scene.validate_prepared()
        manifest = json.loads((scene.data_root / f'{scene.scene_id}_prepare_manifest.json').read_text())
        self.assertEqual(len(manifest['prepared_frames']), 6)
        self.assertEqual(manifest['case_split_counts']['case2'], {'train': 2, 'val': 0, 'test': 1})
        self.assertEqual([row['radar_raw'] for row in manifest['prepared_frames'] if row['case_id'] == 'case2'], [0, 0, 0])

    def test_by_case_split_preserves_empty_radar_test_case(self):
        initial = self.scene('without_xy', multi=True)
        raw = copy.deepcopy(initial.raw)
        raw['dataset_split'] = {'strategy': 'by_case'}
        raw['inputs']['cases'][0]['split'] = 'train'
        raw['inputs']['cases'][1]['split'] = 'test'
        scene = SceneConfig(raw, initial.path)
        with contextlib.redirect_stdout(io.StringIO()):
            scene.validate_raw_inputs()
            prepare.prepare(scene.raw, scene.base_dir, 'symlink', False, None)
            scene.validate_prepared()
        with scene.info_path_for('test').open('rb') as stream:
            rows = pickle.load(stream)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row['case_id'] == 'case2' for row in rows))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch not installed; CPU dataloader check skipped')
    def test_existing_dataloader_empty_pv_padding_on_cpu(self):
        import torch
        # Execute the actual isolated method without eagerly importing all
        # mmdet3d/CUDA extensions. No model or GPU is instantiated.
        source = ast.parse((ROOT / 'datasets/nusc_det_dataset.py').read_text())
        method = next(node for node in ast.walk(source)
                      if isinstance(node, ast.FunctionDef) and node.name == 'transform_radar_pv')
        namespace = {'np': np, 'torch': torch}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<dataset-method>', 'exec'), namespace)
        for training in (False, True):
            holder = SimpleNamespace(max_distance_pv=242., remove_z_axis=False,
                                     radar_signal_mean=0., radar_signal_std=1.,
                                     is_train=training, rda_aug_conf={'drop_ratio': 0.},
                                     max_radar_points_pv=8, radar_has_reliability=False)
            points = namespace['transform_radar_pv'](
                holder, np.empty((0, 7), np.float32), 1., (180, 320),
                (0, 0, 320, 180), False, 0., [0])
            self.assertEqual(tuple(points.shape), (8, 5))
            self.assertTrue(torch.isfinite(points).all().item())
            self.assertEqual(points[0, 3].item(), 0.)

    def test_real_preview_explicit_frame_without_radar(self):
        scene = self.scene('without_xy', empty=True)
        argv = ['preview', '--config', str(scene.path), '--frames', '113', '--out-dir', str(self.root / 'preview')]
        log = io.StringIO()
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(log):
            preview.main()
        self.assertIn('无雷达记录，只绘制 GT', log.getvalue())
        self.assertIsNotNone(cv2.imread(str(self.root / 'preview/frame_000113.jpg')))

    def test_malformed_json_is_not_silently_dropped(self):
        scene = self.scene('without_xy', empty=True)
        (Path(scene.raw['inputs']['annotation_dir']) / '113.json').write_text('{bad json')
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(json.JSONDecodeError):
            prepare.prepare(scene.raw, scene.base_dir, 'symlink', True, None)
        self.assertFalse(scene.data_root.exists())

    def test_prepare_cli_does_not_run_dry_run_first(self):
        scene = self.scene('without_xy')
        real_prepare = prepare.prepare
        with patch.object(prepare, 'prepare', wraps=real_prepare) as execute, \
                contextlib.redirect_stdout(io.StringIO()):
            prepare.main(['prepare', '--config', str(scene.path)])
        self.assertEqual(execute.call_count, 1)
        self.assertFalse(execute.call_args[0][3])
        self.assertTrue(scene.info_path.is_file())

    def test_legacy_run_alias_is_one_prepare_not_a_workflow(self):
        scene = self.scene('without_xy')
        with patch.object(prepare, 'prepare') as execute, \
                contextlib.redirect_stdout(io.StringIO()):
            prepare.main(['run', '--config', str(scene.path)])
        self.assertEqual(execute.call_count, 1)
        self.assertFalse(execute.call_args[0][3])

    def test_check_commands_write_no_prepared_files(self):
        scene = self.scene('with_xy')
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.main(['validate', '--config', str(scene.path)])
            prepare.main(['prepare', '--config', str(scene.path), '--dry-run', '--max-frames', '2'])
        self.assertFalse(scene.data_root.exists())

    def test_completed_preparation_is_not_overwritten(self):
        scene = self.scene('without_xy')
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.main(['prepare', '--config', str(scene.path)])
        original = scene.info_path.read_bytes()
        with self.assertRaises(FileExistsError), contextlib.redirect_stdout(io.StringIO()):
            prepare.main(['prepare', '--config', str(scene.path)])
        self.assertEqual(scene.info_path.read_bytes(), original)

    def test_visibility_none_is_filtered_but_missing_is_kept(self):
        scene = self.scene('without_xy')
        directory = Path(scene.raw['inputs']['annotation_dir'])
        for frame in (112, 113, 114):
            path = directory / ('%s.json' % frame)
            payload = json.loads(path.read_text())
            obj = payload['objects'][0]
            payload['objects'] = []
            for visibility in ('full', 'partial', 'none', None):
                item = copy.deepcopy(obj)
                if visibility is None:
                    item.pop('visibility', None)
                else:
                    item['visibility'] = visibility
                payload['objects'].append(item)
            path.write_text(json.dumps(payload))
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.main(['prepare', '--config', str(scene.path)])
        with scene.info_path.open('rb') as handle:
            infos = pickle.load(handle)
        self.assertEqual([len(row['ann_infos']) for row in infos], [3, 3, 3])

    def test_multicase_by_case_split(self):
        scene = self.scene('with_xy', multi=True)
        raw = copy.deepcopy(scene.raw)
        raw['dataset_split']['strategy'] = 'by_case'
        raw['inputs']['cases'][0]['split'] = 'train'
        raw['inputs']['cases'][1]['split'] = 'test'
        scene = SceneConfig(raw, scene.path)
        scene.path.write_text(json.dumps(scene.raw))
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.main(['prepare', '--config', str(scene.path)])
        for split, count in (('train', 3), ('test', 3), ('val', 0)):
            with scene.info_path_for(split).open('rb') as handle:
                self.assertEqual(len(pickle.load(handle)), count)


if __name__ == '__main__':
    unittest.main()
