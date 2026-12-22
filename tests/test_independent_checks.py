"""Independent check routing and failure tests; GPU execution is mocked."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import test_frame_selection as fixtures


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


environment = load('independent_environment', 'scripts/check_installation.py')
scene_check = load('independent_scene', 'scripts/check_scene_interface.py')
smoke = load('independent_smoke', 'scripts/smoke/smoke_scene.py')
from scripts.data import preview_scene_projection as preview
from scripts.data import scene_preprocess_interface as prepare


class EnvironmentChecks(unittest.TestCase):
    def runtime(self):
        torch = SimpleNamespace(__version__='1.11.0+cu113', version=SimpleNamespace(cuda='11.3'))
        vision = SimpleNamespace(__version__='0.12.0+cu113')
        return {'torch': torch, 'torchvision': vision}

    def test_imports_only_never_runs_cuda(self):
        with patch.object(environment, 'require', side_effect=self.runtime().__getitem__), \
                patch.object(environment, 'check_imports') as imports, \
                patch.object(environment, 'check_torch_cuda') as torch_cuda, \
                patch.object(environment, 'check_native_cuda') as native, \
                contextlib.redirect_stdout(io.StringIO()):
            environment.main(['--imports-only'])
        imports.assert_called_once()
        torch_cuda.assert_not_called()
        native.assert_not_called()

    def test_torch_only_never_checks_project_extensions(self):
        with patch.object(environment, 'require', side_effect=self.runtime().__getitem__), \
                patch.object(environment, 'check_imports') as imports, \
                patch.object(environment, 'check_torch_cuda') as torch_cuda, \
                patch.object(environment, 'check_native_cuda') as native, \
                contextlib.redirect_stdout(io.StringIO()):
            environment.main(['--torch-only'])
        imports.assert_not_called()
        torch_cuda.assert_called_once()
        native.assert_not_called()

    def test_default_runs_both_operator_checks_without_version_rejection(self):
        with patch.object(environment, 'require', side_effect=self.runtime().__getitem__), \
                patch.object(environment, 'check_imports') as imports, \
                patch.object(environment, 'check_torch_cuda') as torch_cuda, \
                patch.object(environment, 'check_native_cuda') as native, \
                contextlib.redirect_stdout(io.StringIO()):
            environment.main([])
        imports.assert_called_once()
        torch_cuda.assert_called_once()
        native.assert_called_once()

    def test_import_failure_is_not_reported_as_pass(self):
        output = io.StringIO()
        with patch.object(environment, 'require', side_effect=self.runtime().__getitem__), \
                patch.object(environment, 'check_imports', side_effect=RuntimeError('missing op')), \
                contextlib.redirect_stdout(output), self.assertRaises(RuntimeError):
            environment.main(['--imports-only'])
        self.assertNotIn('[PASS]', output.getvalue())

    def test_missing_cuda_stops(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with self.assertRaisesRegex(RuntimeError, 'CUDA is unavailable'):
            environment.check_torch_cuda(torch, None)


class SceneChecks(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PreprocessingIntegrationTests('test_multicase_by_case_split')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_real_raw_check_accepts_selected_config_and_writes_nothing(self):
        scene = self.fixture.scene('with_xy', multi=True)
        with contextlib.redirect_stdout(io.StringIO()):
            scene_check.main(['--config', str(scene.path)])
        self.assertFalse(scene.data_root.exists())
        self.assertFalse((self.fixture.root / 'outputs/.crn_preflight').exists())

    def test_prepared_check_does_not_regenerate_data(self):
        scene = self.fixture.scene('without_xy')
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.prepare(scene.raw, scene.base_dir, 'symlink', False, None)
            before = scene.info_path.read_bytes()
            scene_check.main(['--config', str(scene.path), '--prepared'])
        self.assertEqual(scene.info_path.read_bytes(), before)

    def test_prepared_check_missing_output_fails(self):
        scene = self.fixture.scene('with_xy')
        with self.assertRaises(FileNotFoundError):
            scene_check.main(['--config', str(scene.path), '--prepared'])

    def test_preview_filters_none_and_keeps_absent_visibility(self):
        scene = self.fixture.scene('without_xy', empty=True)
        path = Path(scene.raw['inputs']['annotation_dir']) / '112.json'
        data = json.loads(path.read_text())
        original = data['objects'][0]
        data['objects'] = [dict(original, visibility=x) for x in ('full', 'partial', 'none')]
        missing = dict(original)
        missing.pop('visibility', None)
        data['objects'].append(missing)
        path.write_text(json.dumps(data))
        with patch.object(preview, 'draw_box') as draw, contextlib.redirect_stdout(io.StringIO()):
            preview.main(['--config', str(scene.path), '--frames', '112',
                          '--out-dir', str(self.fixture.root / 'preview')])
        self.assertEqual(draw.call_count, 3)

    def test_preview_cannot_claim_success_when_image_write_fails(self):
        scene = self.fixture.scene('without_xy', empty=True)
        with patch.object(preview.cv2, 'imwrite', return_value=False), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            preview.main(['--config', str(scene.path), '--frames', '112',
                          '--out-dir', str(self.fixture.root / 'preview')])


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.shape = self.value.shape
    def cuda(self): return self
    def half(self): return self
    def float(self): return self
    def all(self): return Tensor(self.value.all())
    def item(self): return self.value.item()


class SmokeChecks(unittest.TestCase):
    def runtime(self, finite=True, cuda=True):
        model_output = Tensor([1.] if finite else [float('nan')])
        network = Mock()
        network.cuda.return_value = network
        network.eval.return_value = network
        network.return_value = ([[{'reg': model_output}]], Tensor(np.ones((1, 2))))
        batch = (Tensor(np.ones((1, 1))), {'intrin_mats': Tensor(np.eye(4))},
                 None, [Tensor(np.ones((1, 9)))], [Tensor([0])], None,
                 Tensor([0.]), Tensor(np.ones((1, 1, 5))))
        torch = SimpleNamespace(
            Tensor=Tensor, isfinite=lambda t: Tensor(np.isfinite(t.value)),
            no_grad=contextlib.nullcontext,
            cuda=SimpleNamespace(is_available=lambda: cuda, synchronize=Mock(),
                                 amp=SimpleNamespace(autocast=contextlib.nullcontext)))
        model = SimpleNamespace(model=network, train_dataloader=lambda: [batch])
        def factory(**kwargs):
            self.assertEqual(kwargs['scene_config'], '/unused/scene.json')
            self.assertTrue(kwargs['skip_scene_init'])
            self.assertEqual(kwargs['build_model'], getattr(self, 'expected_build', False))
            return model
        return torch, factory, network

    def execute(self, options, **runtime_options):
        self.expected_build = '--forward' in options
        torch, factory, network = self.runtime(**runtime_options)
        scene = SimpleNamespace(path=Path('/unused/scene.json'), validate_prepared=Mock())
        with patch.object(smoke, 'load_runtime', return_value=(torch, factory)), \
                patch.object(smoke, 'load_scene_config', return_value=scene), \
                contextlib.redirect_stdout(io.StringIO()):
            smoke.main(['--config', str(scene.path)] + options)
        return torch, network

    def test_dataloader_only_never_runs_forward_and_restores_environment(self):
        with patch.dict(os.environ, {'CRN_SCENE_CONFIG': 'original', 'CRN_SKIP_SCENE_INIT': '0'}):
            _, network = self.execute([])
            network.assert_not_called()
            self.assertEqual(os.environ['CRN_SCENE_CONFIG'], 'original')
            self.assertEqual(os.environ['CRN_SKIP_SCENE_INIT'], '0')

    def test_forward_checks_finite_values_and_synchronizes(self):
        torch, network = self.execute(['--forward'])
        network.assert_called_once()
        torch.cuda.synchronize.assert_called_once()

    def test_nan_forward_is_not_pass(self):
        with self.assertRaisesRegex(RuntimeError, 'NaN or Inf'):
            self.execute(['--forward'], finite=False)

    def test_unavailable_gpu_fails_without_claiming_forward(self):
        with self.assertRaisesRegex(RuntimeError, 'visible CUDA GPU'):
            self.execute(['--forward'], cuda=False)


if __name__ == '__main__':
    unittest.main()
