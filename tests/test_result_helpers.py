"""CPU helper tests; numeric plotting logic is real, renderer/encoder are mocked."""
import ast
import contextlib
import csv
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_video():
    spec = importlib.util.spec_from_file_location(
        'result_video', ROOT / 'scripts/evaluation/images_to_video.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_plot_functions():
    source = ROOT / 'scripts/analysis/plot_longitudinal_bias.py'
    functions = [node for node in ast.parse(source.read_text()).body
                 if isinstance(node, ast.FunctionDef)]
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future] + functions, type_ignores=[]))
    fig, ax, plt = Mock(), Mock(), Mock()
    plt.subplots.return_value = (fig, ax)
    plt.rcParams = {}
    namespace = dict(csv=csv, np=np, Path=Path, plt=plt, BIN_WIDTH_M=10., MIN_SCORE=None)
    exec(compile(tree, str(source), 'exec'), namespace)
    return namespace, fig, ax


class PlotHelperTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.functions, self.fig, self.ax = load_plot_functions()

    def csv_file(self, rows):
        path = self.root / 'detections_tp.csv'
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                'case_id', 'frame', 'score', 'x', 'y', 'gt_x', 'gt_y', 'gt_id'])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def row(self, case='case1', x=10., error=.5, score=.8):
        return dict(case_id=case, frame=112, score=score, x=x + error, y=2.,
                    gt_x=x, gt_y=1., gt_id='target1')

    def test_reader_keeps_case_and_error_sign_for_repeated_frames(self):
        path = self.csv_file([self.row(), self.row('case2', error=-.25)])
        records = self.functions['read_tp_rows'](path, None)
        self.assertEqual([r['case_id'] for r in records], ['case1', 'case2'])
        self.assertEqual([r['frame_id'] for r in records], ['112', '112'])
        self.assertEqual([r['signed_dx'] for r in records], [.5, -.25])

    def test_reader_skips_unmatched_rows_and_respects_score_boundary(self):
        fp = self.row()
        fp.update(gt_x='', gt_y='')
        path = self.csv_file([fp, self.row(score=.49), self.row(score=.5)])
        records = self.functions['read_tp_rows'](path, .5)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['score'], .5)

    def test_legacy_csv_without_case_id_remains_readable(self):
        row = self.row()
        del row['case_id']
        path = self.root / 'legacy.csv'
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        records = self.functions['read_tp_rows'](path, None)
        self.assertEqual(records[0]['case_id'], '')

    def test_nonfinite_matched_coordinates_fail(self):
        row = self.row()
        row['x'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            self.functions['read_tp_rows'](self.csv_file([row]), None)

    def test_points_csv_preserves_case_id(self):
        records = self.functions['read_tp_rows'](self.csv_file([self.row('case2')]), None)
        path = self.root / 'points.csv'
        self.functions['save_points'](path, records)
        with path.open() as handle:
            output = list(csv.DictReader(handle))
        self.assertEqual(output[0]['case_id'], 'case2')
        self.assertEqual(float(output[0]['signed_dx']), .5)

    def test_least_squares_is_unchanged_for_identifiable_data(self):
        rows = [dict(gt_x=x, signed_dx=.1 + .02 * x) for x in (10., 20., 30.)]
        slope, intercept = self.functions['plot_bias'](rows, self.root / 'plot', 10.)
        np.testing.assert_allclose([slope, intercept], [.02, .1], atol=1e-12)
        self.assertEqual(self.fig.savefig.call_count, 2)

    def test_single_or_constant_x_samples_do_not_fabricate_fit(self):
        for rows in ([dict(gt_x=10., signed_dx=.5)],
                     [dict(gt_x=10., signed_dx=error) for error in (.1, .2, .3)]):
            slope, intercept = self.functions['plot_bias'](rows, self.root / 'plot', 10.)
            self.assertTrue(np.isnan(slope) and np.isnan(intercept))
        self.assertTrue(any('Linear fit: N/A' in str(call.args)
                            for call in self.ax.text.call_args_list))

    def test_constant_error_correlation_is_reported_as_na(self):
        rows = [dict(gt_x=x, signed_dx=.5) for x in (10., 20., 30.)]
        self.functions['plot_bias'](rows, self.root / 'plot', 10.)
        self.assertIn('Pearson r = N/A', str(self.ax.text.call_args_list))

    def test_final_exact_boundary_is_included_in_bin_means(self):
        rows = [dict(gt_x=x, signed_dx=error)
                for x, error in [(10., 1.)] * 5 + [(20., 2.)] * 5]
        self.functions['plot_bias'](rows, self.root / 'plot', 10.)
        bins = [call for call in self.ax.plot.call_args_list
                if call.kwargs.get('label') == '10 m bin mean']
        self.assertEqual(bins[0].args[0], [15., 25.])
        self.assertEqual(bins[0].args[1], [1., 2.])

    def test_empty_or_invalid_plot_inputs_fail_before_drawing(self):
        for rows, width in (([], 10.), ([dict(gt_x=1., signed_dx=.2)], 0.),
                            ([dict(gt_x=1., signed_dx=.2)], float('nan'))):
            with self.assertRaises(ValueError):
                self.functions['plot_bias'](rows, self.root / 'plot', width)
        self.fig.savefig.assert_not_called()

    def test_main_empty_input_creates_no_outputs(self):
        self.functions.update(INPUT_CSV=self.csv_file([]), OUT_PREFIX=self.root / 'out/plot')
        with self.assertRaisesRegex(RuntimeError, 'No matched'):
            self.functions['main']()
        self.assertFalse((self.root / 'out').exists())

    def test_top_level_paths_are_explicit_current_examples(self):
        source = (ROOT / 'scripts/analysis/plot_longitudinal_bias.py').read_text()
        self.assertNotIn('PROJECT_ROOT', source)
        self.assertNotIn('S2M', source)
        self.assertIn('test_run1/detections_tp.csv', source)


class VideoHelperTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / 'images'
        self.input.mkdir()
        self.output = self.root / 'videos'
        self.video = load_video()

    def frames(self, names):
        for name in names:
            (self.input / name).touch()

    def test_groups_cases_before_numeric_sorting(self):
        self.frames(['case1_frame_10.jpg', 'case1_frame_2.png', 'case1_frame_-0001.jpg', 'case2_frame_2.jpg',
                     'wet_day_case_3_frame_1.JPG', 'ignore.txt'])
        (self.input / 'case1_frame_1.jpg').mkdir()
        groups = self.video.collect_frames(self.input)
        self.assertEqual([n for n, _ in groups['case1']], [-1, 2, 10])
        self.assertEqual([n for n, _ in groups['case2']], [2])
        self.assertIn('wet_day_case_3', groups)

    def test_legacy_and_current_frame_names_are_separate(self):
        self.frames(['frame_2.jpg', 'frame_1.jpg', 'case1_frame_1.jpg'])
        groups = self.video.collect_frames(self.input)
        self.assertEqual([n for n, _ in groups[None]], [1, 2])
        self.assertEqual([n for n, _ in groups['case1']], [1])

    def test_duplicate_frame_with_different_extension_is_rejected(self):
        self.frames(['case1_frame_01.jpg', 'case1_frame_1.png'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.video.collect_frames(self.input)

    def test_missing_input_is_not_an_empty_success(self):
        with self.assertRaises(FileNotFoundError):
            self.video.collect_frames(self.root / 'missing')

    def execute(self, **options):
        settings = dict(INPUT_DIR=self.input, OUTPUT_DIR=self.output, FPS=10,
                        FRAME_STRIDE=1, OUTPUT_SIZE=None, OVERWRITE=False)
        settings.update(options)
        with patch.multiple(self.video, **settings), contextlib.redirect_stdout(io.StringIO()):
            self.video.main()

    def test_empty_directory_is_not_an_empty_success(self):
        with self.assertRaisesRegex(RuntimeError, 'No case_id_frame'):
            self.execute()
        self.assertFalse(self.output.exists())

    def test_checks_all_output_conflicts_before_first_encoding(self):
        self.frames(['case1_frame_1.jpg', 'case2_frame_1.jpg'])
        self.output.mkdir()
        old = self.output / 'case2.mp4'
        old.write_bytes(b'old video')
        with patch.object(self.video.cv2, 'VideoWriter') as writer, \
                self.assertRaises(FileExistsError):
            self.execute()
        writer.assert_not_called()
        self.assertEqual(old.read_bytes(), b'old video')

    def test_case_and_legacy_output_name_collision_is_rejected(self):
        self.frames(['frame_1.jpg', 'frames_frame_2.jpg'])
        with self.assertRaisesRegex(ValueError, 'conflicting video filenames'):
            self.execute()
        self.assertFalse(self.output.exists())

    def test_nonpositive_fps_or_stride_is_rejected(self):
        for options in ({'FPS': 0}, {'FRAME_STRIDE': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.execute(**options)

    def test_encoding_does_not_mix_overlapping_case_frames(self):
        for name, value in [('case1_frame_2.png', 20), ('case1_frame_1.png', 10),
                            ('case2_frame_1.png', 90)]:
            self.assertTrue(cv2.imwrite(str(self.input / name), np.full((16, 32, 3), value, np.uint8)))
        writers = {}
        def factory(path, *args):
            writer = Mock()
            writer.isOpened.return_value = True
            writer.pixels = []
            writer.write.side_effect = lambda image: writer.pixels.append(int(image[0, 0, 0]))
            writers[Path(path).name] = writer
            return writer
        with patch.object(self.video.cv2, 'VideoWriter', side_effect=factory):
            self.execute()
        self.assertEqual(writers['case1.mp4'].pixels, [10, 20])
        self.assertEqual(writers['case2.mp4'].pixels, [90])
        for writer in writers.values():
            writer.release.assert_called_once()

    def test_decoder_failure_is_reported_before_writer(self):
        self.frames(['case1_frame_1.jpg'])
        with patch.object(self.video.cv2, 'VideoWriter') as writer, \
                self.assertRaisesRegex(RuntimeError, 'Cannot read'):
            self.execute()
        writer.assert_not_called()

    def test_encoder_open_failure_is_reported_and_released(self):
        path = self.input / 'case1_frame_1.png'
        cv2.imwrite(str(path), np.zeros((16, 32, 3), np.uint8))
        writer = Mock()
        writer.isOpened.return_value = False
        with patch.object(self.video.cv2, 'VideoWriter', return_value=writer), \
                self.assertRaisesRegex(RuntimeError, 'Cannot open'):
            self.execute()
        writer.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
