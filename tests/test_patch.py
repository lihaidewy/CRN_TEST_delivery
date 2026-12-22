#!/usr/bin/env python3
"""Unit tests for zero-intermediate-file client-world -> CRN adapter (scripts/data/patch.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.scene_config import load_scene_config
from scripts.data import patch
from scripts.data.preview_scene_projection import make_box_corners, project
from scripts.data.scene_preprocess_interface import load_radar_csv, radar_point_to_bev


class PatchInterfaceTests(unittest.TestCase):
    def _client_camera(self):
        extrinsic_client = [
            [0.9872695256424591, -0.15797992854813453, -0.01847236967253424, 0.27958379274001777],
            [-0.032743707463024685, -0.08821663429550414, -0.9955629940165258, 20.138127831903965],
            [0.15564939241542036, 0.9834938587185882, -0.09226644299815666, 4.742857904895167],
            [0.0, 0.0, 0.0, 1.0],
        ]
        intrinsics = {
            'fx': 3775.757160620371,
            'fy': 3778.8182677715768,
            'cx': 1099.3503028823131,
            'cy': 501.7669934361796,
        }
        return intrinsics, extrinsic_client

    def _setup_scene(self, root: Path, rotation_mode: str = 'y_ccw'):
        img_dir = root / 'case1' / 'images'
        ann_dir = root / 'case1' / 'jsons'
        img_dir.mkdir(parents=True)
        ann_dir.mkdir(parents=True)

        cv2.imwrite(str(img_dir / '000001.png'), np.zeros((1296, 2304, 3), dtype=np.uint8))
        cv2.imwrite(str(img_dir / '000002.png'), np.zeros((1296, 2304, 3), dtype=np.uint8))

        csv_path = root / 'case1' / 'radar.csv'
        csv_original = (
            'Frame,X,Y,Speed\n'
            '1,-5.0,80.0,10.0\n'
            '2,-5.0,90.0,10.0\n'
        )
        csv_path.write_text(csv_original, encoding='utf-8')

        intrinsics, extrinsic_client = self._client_camera()
        yaw_by_mode = {
            'x_ccw': math.pi / 2.0,
            'y_ccw': 0.0,
            'y_cw': 0.0,
        }
        raw_jsons = {}
        for frame_id, y_pos in ((1, 80.0), (2, 90.0)):
            payload = {
                'intrinsics': intrinsics,
                'extrinsics_matrix_4x4': extrinsic_client,
                'objects': [
                    {
                        'token': f'car_{frame_id}',
                        'translation': [-5.0, y_pos, 0.0],
                        'size': [4.8, 1.9, 1.7],
                        'rotation': yaw_by_mode[rotation_mode],
                        'velocity': [0.0, 10.0, 0.0],
                    }
                ],
            }
            text = json.dumps(payload)
            (ann_dir / f'{frame_id:06d}.json').write_text(text, encoding='utf-8')
            raw_jsons[frame_id] = text

        extrinsic_crn = patch.convert_extrinsics_4x4(extrinsic_client)
        cfg = {
            'schema_version': 2,
            'scene_id': 'client_single_cfg',
            'inputs': {
                'radar_coordinate_mode': 'with_xy',
                'radar_xy_y_positive': 'right',
                'image_filename_template': '{frame:06d}.png',
                'annotation_filename_template': '{frame:06d}.json',
                'frame_id_offset': 0,
                'radar_columns': {
                    'frame': 'Frame', 'x': 'Y', 'y': 'X', 'radial_speed': 'Speed',
                },
                'cases': [{
                    'case_id': 'case1',
                    'split': 'within_case',
                    'radar_csv': str(csv_path),
                    'image_dir': str(img_dir),
                    'annotation_dir': str(ann_dir),
                }],
            },
            'output': {
                'data_root': str(root / 'prepared'),
                'info_pkl_name': 'client_single_cfg_all.pkl',
                'output_root': str(root / 'outputs'),
            },
            'dataset_split': {
                'strategy': 'within_case_chronological',
                'train_ratio': 0.5,
                'test_ratio': 0.5,
            },
            'calibration': {
                'coordinate_convention': 'world_forward_left_up__camera_right_down_forward',
                'ground_z_world_m': 0.0,
                'camera': {
                    'intrinsics': intrinsics,
                    'image_width': 2304,
                    'image_height': 1296,
                    'world_to_camera_4x4': extrinsic_crn,
                },
                'radar': {
                    'position_world_xy_m': [0.0, 0.0],
                    'yaw_deg': 0.0,
                    'return_height_above_ground_m': 0.0,
                    'signal_feature': {'type': 'none', 'normalization': 'none'},
                },
            },
            'bev': {
                'x_bound_m': [0.0, 192.0],
                'y_bound_m': [-40.0, 40.0],
                'cell_size_m': [0.4, 0.4],
            },
            'model': {
                'input_size_hw': [512, 1408],
                'depth_bound_m': [2.0, 242.0, 2.0],
                'z_bound_m': [-5.0, 3.0],
            },
            'training': {'validate_during_training': False},
        }
        cfg_path = root / 'scene.json'
        cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
        return cfg_path, csv_path, csv_original, ann_dir, raw_jsons, intrinsics, extrinsic_client

    def test_preview_and_prepare_without_intermediate_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path, csv_path, csv_original, ann_dir, raw_jsons, intrinsics, extrinsic_client = (
                self._setup_scene(root, rotation_mode='y_ccw')
            )

            patch.main([
                'preview',
                '--config', str(cfg_path),
                '--rotation-mode', 'y_ccw',
                '--case-id', 'case1',
                '--frames', '1,2',
            ])
            preview_dir = root / 'outputs' / 'preprocess_preview' / 'case1'
            self.assertTrue((preview_dir / 'frame_000001.jpg').is_file())
            self.assertTrue((preview_dir / 'frame_000002.jpg').is_file())

            patch.main([
                'prepare',
                '--config', str(cfg_path),
                '--rotation-mode', 'y_ccw',
            ])

            self.assertEqual(csv_path.read_text(encoding='utf-8'), csv_original)
            for frame_id, text in raw_jsons.items():
                self.assertEqual((ann_dir / f'{frame_id:06d}.json').read_text(encoding='utf-8'), text)

            self.assertFalse((root / 'annotations').exists())
            self.assertEqual([p.name for p in root.glob('*.json')], ['scene.json'])

            scene = load_scene_config(cfg_path)
            scene.validate_prepared()

            with (scene.info_path_for('train')).open('rb') as handle:
                train_infos = pickle.load(handle)
            self.assertEqual(len(train_infos), 1)
            ann = train_infos[0]['ann_infos'][0]
            np.testing.assert_allclose(ann['translation'], [80.0, 5.0, 0.85], atol=1e-6)
            np.testing.assert_allclose(ann['rotation'], [1.0, 0.0, 0.0, 0.0], atol=1e-6)

            K = np.array([
                [intrinsics['fx'], 0.0, intrinsics['cx']],
                [0.0, intrinsics['fy'], intrinsics['cy']],
                [0.0, 0.0, 1.0],
            ])
            pt = load_radar_csv(csv_path, scene.raw['inputs']['radar_columns'], 'with_xy', 'none')[1][0]
            xyz_crn, _ = radar_point_to_bev(pt, scene.raw)
            np.testing.assert_allclose(xyz_crn, [80.0, 5.0, 0.0], atol=1e-6)
            px_crn, ok_crn = project(xyz_crn[None], scene.world_to_standard_camera, K)
            px_cli, ok_cli = project(
                np.array([[-5.0, 80.0, 0.0]]), np.asarray(extrinsic_client, dtype=np.float64), K)
            self.assertTrue(ok_crn[0] and ok_cli[0])
            np.testing.assert_allclose(px_crn, px_cli, atol=1e-4)

    def test_rotation_modes_produce_expected_yaw(self):
        delta = math.radians(15.0)
        for mode, raw_yaw in (('x_ccw', math.pi / 2.0 + delta), ('y_ccw', delta), ('y_cw', -delta)):
            obj = {
                'translation': [0.0, 50.0, 0.0],
                'size': [4.5, 1.8, 1.6],
                'rotation': raw_yaw,
            }
            payload = {'objects': [obj]}
            patch.transform_annotation_inplace(payload, rotation_mode=mode)
            np.testing.assert_allclose(payload['objects'][0]['translation'], [50.0, 0.0, 0.0], atol=1e-6)
            self.assertAlmostEqual(payload['objects'][0]['rotation'], delta, places=6)
            corners = make_box_corners(payload['objects'][0])
            self.assertEqual(corners.shape, (8, 3))


if __name__ == '__main__':
    unittest.main()
