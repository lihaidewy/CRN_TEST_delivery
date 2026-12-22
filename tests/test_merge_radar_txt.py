"""TXT integration tests: standard library only, temporary datasets only."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.data import merge_radar_txt as merge


class MergeRadarTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = self.root / 'raw' / 'case1'
        self.output = self.root / 'output' / 'case1'

    def txt(self, seq, name, text):
        path = self.case / seq / 'radar' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        return path

    def rows(self):
        with (self.output / 'radar.csv').open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.reader(handle))

    def test_merge_sequences_preserves_all_columns_and_skips_empty(self):
        self.txt('seq1', '000122.txt', 'X Y Speed Extra\n10 2 3 hello\n')
        self.txt('seq2', '000123.txt', '')
        self.txt('seq2', '000124.txt', 'X Y Speed Extra\n')
        self.txt('seq2', '000125.txt', 'X Y Speed Extra\n20 4 5 world\n')
        counts = merge._merge_case(self.case, self.output)
        self.assertEqual(counts[:3], (4, 2, 2))
        self.assertEqual(self.rows(), [['Frame', 'X', 'Y', 'Speed', 'Extra'],
                                      ['122', '10', '2', '3', 'hello'],
                                      ['125', '20', '4', '5', 'world']])

    def test_existing_frame_header_case_is_preserved(self):
        for spelling in ('Frame', 'frame', 'FRAME'):
            with self.subTest(spelling=spelling):
                case = self.root / spelling
                path = case / 'seq1/radar/000122.txt'
                path.parent.mkdir(parents=True)
                path.write_text(spelling + ',X,Y\n122,1,2\n')
                out = self.root / ('out_' + spelling)
                merge._merge_case(case, out)
                with (out / 'radar.csv').open(encoding='utf-8-sig') as handle:
                    rows = list(csv.reader(handle))
                self.assertEqual(rows[0], [spelling, 'X', 'Y'])
                self.assertEqual(len(rows[1]), 3)

    def test_duplicate_frames_across_sequences_fail_without_csv(self):
        self.txt('seq1', '1.txt', 'X,Y\n1,2\n')
        self.txt('seq2', '000001.txt', 'X,Y\n3,4\n')
        with self.assertRaisesRegex(ValueError, '帧号重复'):
            merge._merge_case(self.case, self.output)
        self.assertFalse((self.output / 'radar.csv').exists())

    def test_header_or_width_mismatch_fails(self):
        for text in ('Y,X\n2,1\n', 'X,Y\n1\n'):
            with self.subTest(text=text):
                self.txt('seq1', '1.txt', 'X,Y\n1,2\n')
                self.txt('seq1', '2.txt', text)
                with self.assertRaises(ValueError):
                    merge._merge_case(self.case, self.output)
                self.assertFalse((self.output / 'radar.csv').exists())

    def test_frame_mismatch_leaves_no_csv_or_temporary_file(self):
        self.txt('seq1', '1.txt', 'Frame,X,Y\n999,1,2\n')
        with self.assertRaisesRegex(ValueError, '不一致'):
            merge._merge_case(self.case, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_duplicate_frame_columns_fail(self):
        self.txt('seq1', '1.txt', 'Frame,frame,X\n1,1,2\n')
        with self.assertRaisesRegex(ValueError, '重复列名'):
            merge._merge_case(self.case, self.output)

    def test_existing_output_is_not_overwritten(self):
        self.txt('seq1', '1.txt', 'X,Y\n1,2\n')
        merge._merge_case(self.case, self.output)
        before = (self.output / 'radar.csv').read_bytes()
        with self.assertRaises(FileExistsError):
            merge._merge_case(self.case, self.output)
        self.assertEqual((self.output / 'radar.csv').read_bytes(), before)

    def test_multiple_cases_keep_their_own_frame_numbers(self):
        self.txt('seq1', '1.txt', 'X;Y;Speed\n1;2;3\n')
        other = self.case.parent / 'case2/seq1/radar/1.txt'
        other.parent.mkdir(parents=True)
        other.write_text('X;Y;Speed\n4;5;6\n')
        with patch.object(merge, 'INPUT_ROOT', self.case.parent), \
                patch.object(merge, 'OUTPUT_ROOT', self.output.parent), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(merge.main(), 0)
        self.assertTrue((self.output.parent / 'case1/radar.csv').exists())
        self.assertTrue((self.output.parent / 'case2/radar.csv').exists())

    def test_all_empty_cannot_invent_a_csv_header(self):
        self.txt('seq1', '1.txt', '')
        with self.assertRaisesRegex(ValueError, '所有雷达 TXT 都为空'):
            merge._merge_case(self.case, self.output)


if __name__ == '__main__':
    unittest.main()
