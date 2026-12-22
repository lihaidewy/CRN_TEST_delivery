"""Training CLI/Trainer wiring tests. No real model, CUDA or training runs."""
import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exps import scene_training as train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.scene = SimpleNamespace(
            path=self.root / 'scene.json', output_root=self.root / 'outputs',
            init_checkpoint=None, validate_training_assets=Mock(),
            raw={'training': dict(epochs=100, batch_size=2, seed=7,
                                 checkpoint_every_n_epochs=8,
                                 validate_during_training=False,
                                 validation_every_n_epochs=5)})
        self.runtime = SimpleNamespace(
            torch=SimpleNamespace(load=Mock(), cuda=SimpleNamespace(is_available=lambda: True)),
            pl=SimpleNamespace(seed_everything=Mock(), Trainer=Mock()),
            model_class=Mock(), ModelCheckpoint=Mock(), ModelSummary=Mock(),
            RollingEpochLogger=Mock())

    def args(self, *extra):
        return train.build_parser().parse_args(['--config', str(self.scene.path)] + list(extra))

    def resume(self, epoch=9):
        path = self.root / 'last.ckpt'
        path.touch()
        self.runtime.torch.load.return_value = dict(
            state_dict={}, optimizer_states=[{}], lr_schedulers=[{}], epoch=epoch, global_step=30)
        return path

    def execute(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            train.run_training(self.scene, self.args(*args), self.runtime)
        return self.runtime.pl.Trainer.call_args.kwargs

    def test_json_defaults_reach_model_and_trainer(self):
        kwargs = self.execute()
        self.assertEqual(kwargs['max_epochs'], 100)
        self.assertEqual(kwargs['precision'], 16)
        self.assertEqual(kwargs['devices'], [0])
        self.runtime.pl.seed_everything.assert_called_once_with(7)
        model_args = self.runtime.model_class.call_args.kwargs
        self.assertEqual(model_args['scene_config'], str(self.scene.path))
        self.assertEqual(model_args['batch_size_per_device'], 2)
        self.assertFalse(model_args['skip_scene_init'])
        self.runtime.pl.Trainer.return_value.fit.assert_called_once_with(
            self.runtime.model_class.return_value, ckpt_path=None)
        self.runtime.pl.Trainer.return_value.test.assert_not_called()
        self.runtime.pl.Trainer.return_value.predict.assert_not_called()

    def test_cli_overrides_json_including_zero_seed(self):
        output = self.root / 'custom'
        kwargs = self.execute('--epochs', '50', '--batch-size', '1', '--seed', '0',
                              '--precision', '32', '--output-dir', str(output))
        self.assertEqual(kwargs['max_epochs'], 50)
        self.assertEqual(kwargs['precision'], 32)
        self.assertEqual(kwargs['default_root_dir'], str(output))
        self.runtime.pl.seed_everything.assert_called_once_with(0)
        self.assertEqual(self.runtime.model_class.call_args.kwargs['batch_size_per_device'], 1)

    def test_checkpoint_saved_without_validation(self):
        kwargs = self.execute()
        self.assertEqual(kwargs['limit_val_batches'], 0.0)
        self.runtime.ModelCheckpoint.assert_called_once_with(
            every_n_epochs=8, save_top_k=-1, save_last=True, save_on_train_epoch_end=True)

    def test_validation_frequency_and_full_val_from_json(self):
        self.scene.raw['training']['validate_during_training'] = True
        kwargs = self.execute()
        self.assertEqual(kwargs['limit_val_batches'], 1.0)
        self.assertEqual(kwargs['check_val_every_n_epoch'], 5)

    def test_finetuning_uses_initialization_not_lightning_resume(self):
        self.scene.init_checkpoint = self.root / 'initialization.ckpt'
        self.execute()
        self.scene.validate_training_assets.assert_called_once_with(require_init_checkpoint=True)
        self.assertFalse(self.runtime.model_class.call_args.kwargs['skip_scene_init'])
        self.assertIsNone(self.runtime.pl.Trainer.return_value.fit.call_args.kwargs['ckpt_path'])

    def test_resume_passes_complete_checkpoint_and_skips_initialization(self):
        path = self.resume()
        self.scene.init_checkpoint = self.root / 'nonexistent_init.ckpt'
        kwargs = self.execute('--resume', str(path), '--epochs', '60')
        self.assertEqual(kwargs['max_epochs'], 60)
        self.scene.validate_training_assets.assert_called_once_with(require_init_checkpoint=False)
        self.assertTrue(self.runtime.model_class.call_args.kwargs['skip_scene_init'])
        self.assertEqual(self.runtime.pl.Trainer.return_value.fit.call_args.kwargs['ckpt_path'], str(path))

    def test_additional_epochs_counts_completed_epochs(self):
        path = self.resume(epoch=9)
        kwargs = self.execute('--resume', str(path), '--additional-epochs', '50')
        self.assertEqual(kwargs['max_epochs'], 60)

    def test_already_completed_target_stops(self):
        path = self.resume(epoch=9)
        with self.assertRaisesRegex(ValueError, 'must exceed'):
            self.execute('--resume', str(path), '--epochs', '10')
        self.runtime.model_class.assert_not_called()

    def test_weights_only_checkpoint_cannot_be_used_for_resume(self):
        path = self.resume()
        self.runtime.torch.load.return_value = {'state_dict': {}}
        with self.assertRaisesRegex(ValueError, 'full Lightning'):
            self.execute('--resume', str(path))

    def test_resume_requires_optimizer_and_scheduler_state(self):
        path = self.resume()
        self.runtime.torch.load.return_value['optimizer_states'] = []
        with self.assertRaisesRegex(ValueError, 'complete optimizer'):
            self.execute('--resume', str(path))

    def test_missing_checkpoint_does_not_construct_model(self):
        with self.assertRaises(FileNotFoundError):
            self.execute('--resume', str(self.root / 'missing.ckpt'))
        self.runtime.model_class.assert_not_called()

    def test_invalid_limits_batch_size_and_additional_epochs(self):
        for args in (('--epochs', '2'), ('--batch-size', '0'),
                     ('--limit-train-batches', '0'), ('--additional-epochs', '5')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                train.training_options(self.scene, self.args(*args))

    def test_epoch_options_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args('--epochs', '50', '--additional-epochs', '10')

    def test_short_run_limit_is_batch_count_not_fraction(self):
        kwargs = self.execute('--epochs', '3', '--limit-train-batches', '1', '--no-rolling-log')
        self.assertIs(type(kwargs['limit_train_batches']), int)
        self.assertEqual(kwargs['limit_train_batches'], 1)
        self.runtime.RollingEpochLogger.assert_not_called()

    def test_no_cuda_fails_without_fit(self):
        self.runtime.torch.cuda.is_available = lambda: False
        with self.assertRaisesRegex(RuntimeError, 'visible CUDA GPU'):
            self.execute()
        self.runtime.model_class.assert_not_called()
        self.runtime.pl.Trainer.assert_not_called()

    def test_cli_works_without_scene_environment_variable(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(train, 'load_scene', return_value=self.scene), \
                patch.object(train, 'load_runtime', return_value=self.runtime), \
                contextlib.redirect_stdout(io.StringIO()):
            train.main(['--config', str(self.scene.path)])
        self.runtime.pl.Trainer.return_value.fit.assert_called_once()

    def test_actual_entry_help_requires_no_torch_or_dataset(self):
        result = subprocess.run([sys.executable, str(ROOT / 'exps/det/CRN_scene_dynamic.py'), '--help'],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--config', result.stdout)
        self.assertIn('--resume', result.stdout)

    def test_gpu_visibility_is_not_changed(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'GPU-assigned'}):
            self.execute()
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], 'GPU-assigned')


class ModelConfigurationTests(unittest.TestCase):
    """Execute the actual constructor with a lightweight base and model stub."""
    def model_class(self, scene, torch):
        source = ast.parse((ROOT / 'exps/det/CRN_scene_dynamic.py').read_text())
        node = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == 'CRNDynamicScene')
        class Base:
            def __init__(self, *args, **kwargs):
                self.ida_aug_conf, self.bda_aug_conf = {}, {}
                self.backbone_img_conf, self.fuser_conf = {}, {}
                self.backbone_pts_conf = dict(pts_voxel_layer={}, pts_voxel_encoder={}, pts_middle_encoder={})
                self.head_conf = dict(bbox_coder={}, train_cfg={}, test_cfg={})
                self.loaded_init = None
            def _load_optional_init_checkpoint(self, path): self.loaded_init = path
        from config.model_config import base_model_configs
        namespace = dict(SceneLightningModel=Base, base_model_configs=base_model_configs,
                         SCENE_CONFIG_ENV='CRN_SCENE_CONFIG', os=os,
                         Path=Path, torch=torch, load_scene_config=lambda p: scene,
                         build_network=Mock())
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        tree = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
        exec(compile(tree, '<actual-constructor>', 'exec'), namespace)
        return namespace['CRNDynamicScene']

    def scene(self, root, init=None):
        from config.scene_config import load_scene_config
        real = load_scene_config(ROOT / 'configs/scene_template.json')
        return SimpleNamespace(
            raw=real.raw, derived=real.derived, scene_id=real.scene_id,
            validate_prepared=Mock(), data_root=root / 'data', output_root=root / 'outputs',
            info_path_for=lambda split: root / (split + '.pkl'), init_checkpoint=init,
            radar_signal_parameters=lambda **kw: dict(type='none', normalization='none', mean=0., std=1., count=0))

    def test_explicit_scene_output_and_skip_override_legacy_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            init = root / 'init.ckpt'
            init.touch()
            scene = self.scene(root, init)
            torch = SimpleNamespace(load=Mock(return_value={'state_dict': {}}))
            cls = self.model_class(scene, torch)
            with patch.dict(os.environ, {'CRN_SKIP_SCENE_INIT': '1', 'CRN_SCENE_CONFIG': 'wrong',
                                        'CRN_STEP8B': '0', 'CRN_STEP8B_INIT_CKPT': '',
                                        'CRN_STEP8B_AUDIT': '0'}), contextlib.redirect_stdout(io.StringIO()):
                model = cls(scene_config=str(root / 'explicit.json'), skip_scene_init=False,
                            default_root_dir=str(root / 'custom'), batch_size_per_device=3)
            self.assertEqual(model.loaded_init, init)
            self.assertEqual(model.default_root_dir, str(root / 'custom'))
            self.assertEqual(model.batch_size_per_device, 3)
            torch.load.assert_called_once()

    def test_explicit_resume_skip_prevents_initial_checkpoint_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene = self.scene(root, root / 'missing.ckpt')
            torch = SimpleNamespace(load=Mock())
            cls = self.model_class(scene, torch)
            with patch.dict(os.environ, {'CRN_SKIP_SCENE_INIT': '0', 'CRN_STEP8B': '0',
                                        'CRN_STEP8B_INIT_CKPT': '', 'CRN_STEP8B_AUDIT': '0'}), \
                    contextlib.redirect_stdout(io.StringIO()):
                model = cls(scene_config='explicit.json', skip_scene_init=True)
            torch.load.assert_not_called()
            self.assertIsNone(model.loaded_init)


if __name__ == '__main__':
    unittest.main()
