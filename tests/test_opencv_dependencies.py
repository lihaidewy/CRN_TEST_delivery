"""Runtime dependency checks and optional Python 3.8 reference profile."""
import importlib.util
from pathlib import Path
import unittest
import warnings
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_script('check_installation')


class OpenCVDependencyTests(unittest.TestCase):
    def check_distributions(self, installed, allow_missing=False):
        def version(name):
            if name not in installed:
                raise check.metadata.PackageNotFoundError(name)
            return installed[name]
        with patch.object(check.metadata, 'version', side_effect=version):
            return check.check_opencv_distribution(allow_missing=allow_missing)

    def test_clean_environment_allows_initial_install(self):
        self.check_distributions({}, allow_missing=True)

    def test_single_distribution_passes_without_old_profile_restriction(self):
        self.check_distributions({'opencv-python': '4.8.1.78'})
        self.check_distributions({'opencv-python-headless': '4.8.1.78'})

    def test_missing_distribution_metadata_is_not_a_runtime_failure(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.check_distributions({})
        self.assertTrue(any('No OpenCV distribution metadata' in str(item.message)
                            for item in caught))

    def test_multiple_distributions_warn_but_do_not_block(self):
        installed = {'opencv-python': '4.13.0.92',
                     'opencv-python-headless': '4.11.0.86'}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = self.check_distributions(installed)
        self.assertEqual(result, installed)
        self.assertTrue(any('Multiple OpenCV distributions' in str(item.message)
                            for item in caught))

    def test_python38_profile_records_the_tested_baseline(self):
        lines = (ROOT / 'environment/requirements_py38.txt').read_text().splitlines()
        self.assertIn('opencv-python==4.8.1.78', lines)
        self.assertIn('lyft-dataset-sdk==0.0.8', lines)
        self.assertIn('-c constraints_py38.txt', lines)
        requirements = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith('#')]
        self.assertFalse(any('headless' in line or 'third_party/wheels' in line for line in requirements))

    def test_optional_baseline_constraints_block_other_cv2_owners(self):
        lines = (ROOT / 'environment/constraints_py38.txt').read_text().splitlines()
        for name in ('opencv-python-headless', 'opencv-contrib-python', 'opencv-contrib-python-headless'):
            self.assertIn(name + '<0', lines)

    def test_optional_clean_environment_baseline_has_core_versions(self):
        lines = (ROOT / 'environment/constraints_py38.txt').read_text().splitlines()
        for requirement in ('torch==1.11.0', 'torchvision==0.12.0',
                            'mmcv-full==1.6.0', 'numpy==1.23.5'):
            self.assertIn(requirement, lines)

    def test_root_requirements_is_reference_only(self):
        lines = (ROOT / 'requirements.txt').read_text().splitlines()
        self.assertTrue(any('Reference only' in line for line in lines))
        self.assertFalse(any(line.strip().startswith('-r ') for line in lines))


if __name__ == '__main__':
    unittest.main()
