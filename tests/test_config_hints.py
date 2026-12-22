"""Actual configuration failure paths; only temporary files, no Torch or install."""
import copy
import json
from pathlib import Path
import re
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.scene_config import SceneConfig
from scripts.data.frame_selection import FRAME_SELECTION_POLICY
from scripts.data.scene_preprocess_interface import build_parser


class ConfigurationHintTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "project's data"
        self.root.mkdir()
        config = json.loads((ROOT / 'configs/scene_template.json').read_text())
        config['dataset_split'] = {'strategy': 'none'}
        config['training']['validate_during_training'] = False
        config['output']['data_root'] = str(self.root / 'prepared')
        config['training']['init_checkpoint'] = None
        self.scene = SceneConfig(copy.deepcopy(config), self.root / 'scene config.json')

    def prepared_files(self):
        self.scene.data_root.mkdir()
        self.scene.info_path.touch()
        return self.scene.data_root / (self.scene.scene_id + '_prepare_manifest.json')

    def assert_prepare_hint(self, exception):
        match = re.search(r'`(python [^`]+)`', str(exception))
        self.assertIsNotNone(match, str(exception))
        command = shlex.split(match.group(1))
        self.assertEqual(command, ['python', 'scripts/data/scene_preprocess_interface.py',
                                   'prepare', '--config', str(self.scene.path)])
        parsed = build_parser().parse_args(command[2:])
        self.assertEqual(parsed.config, self.scene.path)
        self.assertNotIn('crn_scene.py', str(exception))

    def test_missing_auto_signal_stats_recommends_independent_prepare(self):
        self.scene.raw['calibration']['radar']['signal_feature'].update(
            type='snr', normalization='auto')
        with self.assertRaises(FileNotFoundError) as error:
            self.scene.radar_signal_parameters(require_auto=True)
        self.assert_prepare_hint(error.exception)
        self.assertFalse(self.scene.data_root.exists())

    def test_missing_manifest_recommends_independent_prepare(self):
        self.prepared_files()
        with patch.object(SceneConfig, '_raw_annotations_have_visibility', return_value=True), \
                self.assertRaises(ValueError) as error:
            self.scene.validate_prepared()
        self.assert_prepare_hint(error.exception)

    def test_visibility_mismatch_recommends_independent_prepare_without_writing(self):
        manifest = self.prepared_files()
        manifest.write_text(json.dumps(dict(
            frame_selection_policy=FRAME_SELECTION_POLICY, visibility_filter=[],
            radar_signal_statistics={'feature_type': 'none'})))
        before = manifest.read_bytes()
        with patch.object(SceneConfig, '_raw_annotations_have_visibility', return_value=True), \
                self.assertRaises(ValueError) as error:
            self.scene.validate_prepared()
        self.assert_prepare_hint(error.exception)
        self.assertEqual(manifest.read_bytes(), before)

    def test_all_four_old_command_strings_are_replaced(self):
        source = (ROOT / 'config/scene_config.py').read_text()
        self.assertNotIn('scripts/crn_scene.py', source)
        self.assertEqual(source.count('scripts/data/scene_preprocess_interface.py prepare --config'), 4)


if __name__ == '__main__':
    unittest.main()
