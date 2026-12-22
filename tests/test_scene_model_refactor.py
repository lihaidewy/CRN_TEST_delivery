"""CPU refactor tests: execute constructors/methods without importing Torch/CUDA."""
import ast
import contextlib
import copy
from functools import partial
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.model_config import base_model_configs
from config.scene_config import SceneConfig


def class_node(path, name):
    return next(item for item in ast.parse((ROOT / path).read_text()).body
                if isinstance(item, ast.ClassDef) and item.name == name)


def execute_class(node, namespace):
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    exec(compile(tree, '<actual-refactored-class>', 'exec'), namespace)
    return namespace[node.name]


def make_scene(config, root):
    scene = SceneConfig(copy.deepcopy(config), root / 'scene.json')
    scene.validate_prepared = Mock()
    return scene


def constructor(scene):
    class Lightning:
        def __init__(self): pass
    datasets, dataloaders, build = Mock(), Mock(), Mock()
    torch = SimpleNamespace(load=Mock(), utils=SimpleNamespace(data=SimpleNamespace(DataLoader=dataloaders)))
    namespace = dict(LightningModule=Lightning, torch=torch,
                     NuscDatasetRadarDet=datasets, collate_fn=lambda **kw: None,
                     partial=partial, synchronize=Mock(), math=math, os=os, Path=Path,
                     base_model_configs=base_model_configs,
                     SCENE_CONFIG_ENV='CRN_SCENE_CONFIG', load_scene_config=lambda path: scene,
                     build_network=build, build_optimizer=Mock(), MultiStepLR=Mock())
    execute_class(class_node('exps/scene_model.py', 'SceneLightningModel'), namespace)
    cls = execute_class(class_node('exps/det/CRN_scene_dynamic.py', 'CRNDynamicScene'), namespace)
    return cls, namespace


class RefactorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fixture = json.loads((ROOT / 'tests/fixtures/model_configs_before_step8.json').read_text())
        self.scene = make_scene(self.fixture['cases'][0]['config'], self.root)

    def construct(self, scene=None, **kwargs):
        cls, namespace = constructor(scene or self.scene)
        with contextlib.redirect_stdout(io.StringIO()):
            model = cls(scene_config='explicit.json', **kwargs)
        return model, namespace

    def test_effective_configs_equal_old_chain_for_two_geometries(self):
        for case in self.fixture['cases']:
            with self.subTest(case=case['name']):
                scene = make_scene(case['config'], self.root)
                model, ns = self.construct(scene, skip_scene_init=False)
                actual = {key: getattr(model, key) for key in case['expected']}
                expected = copy.deepcopy(case['expected'])
                # The historical reference used MMCV's online torchvision alias.
                # Delivery now ships the exact torchvision 0.12.0 checkpoint locally.
                expected['backbone_img_conf']['img_backbone_conf']['init_cfg']['checkpoint'] = str(
                    ROOT / 'pretrained/imagenet/resnet50-0676ba61.pth')
                self.assertEqual(json.loads(json.dumps(actual)), expected)
                ns['build_network'].assert_called_once()
                self.assertEqual(len(model.head_conf['tasks']), 6)

    def test_configs_are_deeply_independent(self):
        first, second = base_model_configs(), base_model_configs()
        first['head_conf']['common_heads']['reg'] = (100, 100)
        first['backbone_img_conf']['img_backbone_conf']['depth'] = 18
        self.assertEqual(second['head_conf']['common_heads']['reg'], (2, 2))
        self.assertEqual(second['backbone_img_conf']['img_backbone_conf']['depth'], 50)

    def test_dataloader_only_constructs_no_network_loads_no_checkpoint_writes_no_files(self):
        self.scene.raw['training']['init_checkpoint'] = str(self.root / 'missing.ckpt')
        model, ns = self.construct(build_model=False, skip_scene_init=True)
        ns['build_network'].assert_not_called()
        ns['torch'].load.assert_not_called()
        self.assertFalse(hasattr(model, 'model'))
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertFalse(hasattr(model, 'evaluator'))

    def test_resume_eval_skip_pretrained_but_keep_layer_configuration(self):
        model, ns = self.construct(skip_scene_init=True)
        self.assertIsNone(model.backbone_img_conf['img_backbone_conf']['init_cfg'])
        self.assertEqual(model.backbone_img_conf['img_backbone_conf']['depth'], 50)
        ns['torch'].load.assert_not_called()
        ns['build_network'].assert_called_once()

    def test_old_experiment_environment_no_longer_overrides_network_or_lr(self):
        with patch.dict(os.environ, {'CRN_STEP8B': '1', 'CRN_STEP8B_INIT_CKPT': '/missing',
                                    'CRN_STEP8B_AUDIT': '1', 'CRN_S3_INIT_CKPT': 'unchanged'}):
            model, ns = self.construct(skip_scene_init=True)
            self.assertEqual(model.dynamic_learning_rate, self.scene.raw['training']['learning_rate'])
            self.assertFalse(hasattr(model, 'step8b_enabled'))
            self.assertEqual(os.environ['CRN_S3_INIT_CKPT'], 'unchanged')
            self.assertEqual(list(self.root.iterdir()), [])

    def test_optimizer_uses_json_and_original_milestones(self):
        model, ns = self.construct(skip_scene_init=True)
        model.trainer = SimpleNamespace(max_epochs=100)
        with contextlib.redirect_stdout(io.StringIO()):
            optimizers, schedulers = model.configure_optimizers()
        self.assertEqual(ns['build_optimizer'].call_args.args[1],
                         dict(type='AdamW', lr=5e-5, weight_decay=1e-4))
        self.assertEqual(ns['MultiStepLR'].call_args.kwargs,
                         dict(milestones=[30, 70], gamma=.1))

    def test_core_modules_do_not_import_legacy_s3_or_evaluator(self):
        forbidden = ('CRN_s3_portable', 'CRN_r50_', 'exps.base_exp', 'exps.base_cli',
                     'config.paths', 'layers.refiner', 'evaluators.det_evaluators')
        for path in ('exps/det/CRN_scene_dynamic.py', 'exps/scene_model.py',
                     'config/model_config.py', 'models/camera_radar_net_det.py'):
            source = (ROOT / path).read_text()
            self.assertFalse(any(name in source for name in forbidden), path)
            self.assertNotIn('CRN_STEP8B', source)

    def test_training_validation_dataloaders_and_scheduler_math_unchanged(self):
        node = class_node('exps/scene_model.py', 'SceneLightningModel')
        methods = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
        for name, original_source in self.fixture['methods'].items():
            with self.subTest(method=name):
                expected = ast.parse(original_source).body[0]
                self.assertEqual(ast.dump(methods[name], include_attributes=False),
                                 ast.dump(expected, include_attributes=False))

    def test_dataloader_parameters_and_flags_preserved(self):
        model, ns = self.construct(build_model=False, skip_scene_init=True)
        model.train_dataloader()
        kwargs = ns['NuscDatasetRadarDet'].call_args.kwargs
        self.assertEqual(kwargs['classes'], ['car'])
        self.assertTrue(kwargs['return_image'] and kwargs['return_depth'] and kwargs['return_radar_pv'])
        self.assertTrue(kwargs['remove_z_axis'])
        self.assertEqual(kwargs['radar_pv_num_features'], 7)
        self.assertEqual(kwargs['max_radar_points_pv'], 1536)
        self.assertEqual(kwargs['radar_signal_mean'], 0)
        self.assertEqual(kwargs['radar_signal_std'], 1)
        self.assertEqual(ns['torch'].utils.data.DataLoader.call_args.kwargs['drop_last'], True)
        model.val_dataloader()
        self.assertFalse(ns['NuscDatasetRadarDet'].call_args.kwargs['is_train'])
        self.assertNotIn('drop_last', ns['torch'].utils.data.DataLoader.call_args.kwargs)

    def test_radar_checkpoint_metadata_rules_preserved(self):
        model, _ = self.construct(skip_scene_init=True)
        checkpoint = {}
        model.on_save_checkpoint(checkpoint)
        model.on_load_checkpoint(checkpoint)
        self.assertEqual(checkpoint['crn_radar_signal']['type'], 'none')
        with self.assertRaises(ValueError):
            model.on_load_checkpoint({})
        with contextlib.redirect_stdout(io.StringIO()) as output:
            model.validate_checkpoint_radar_signal({'crn_radar_signal': {'type': 'snr'}}, 'evaluation')
        self.assertIn('WARNING', output.getvalue())
        with self.assertRaises(ValueError):
            model.on_load_checkpoint({'crn_radar_signal': {'type': 'snr'}})

    def test_transfer_keeps_geometry_exclusion_and_checks_missing_layers(self):
        model, ns = self.construct(skip_scene_init=True)
        path = self.root / 'init.ckpt'
        path.touch()
        value = SimpleNamespace(shape=(2, 3))
        geometry = 'model.backbone_img.frustum'
        ns['torch'].load.return_value = {'state_dict': {'model.weight': value, geometry: value}}
        model.state_dict = lambda: {'model.weight': value, geometry: value}
        model.load_state_dict = Mock(return_value=([geometry], []))
        with contextlib.redirect_stdout(io.StringIO()):
            model._load_optional_init_checkpoint(path)
        model.load_state_dict.assert_called_once_with({'model.weight': value}, strict=False)
        model.load_state_dict.return_value = (['model.required.weight'], [])
        with self.assertRaisesRegex(RuntimeError, 'Unexpected transfer mismatch'):
            model._load_optional_init_checkpoint(path)


if __name__ == '__main__':
    unittest.main()

