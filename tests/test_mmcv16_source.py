"""MMCV 1.6.0 source/docs tests: never compile, install, import Torch or use a GPU."""
import ast
import hashlib
from pathlib import Path
import re
import subprocess
import tarfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'mmcv_offline/mmcv-full-1.6.0.tar.gz'
EXPECTED_SHA256 = '2ac60fb2ff75ef93c53b68f10a095a4929d67aedbd95c02641e1e5258d12b874'


class MMCV16SourceTests(unittest.TestCase):
    def test_official_source_size_and_digest(self):
        self.assertEqual(ARCHIVE.stat().st_size, 554896)
        self.assertEqual(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), EXPECTED_SHA256)

    def test_members_are_local_source_paths_not_links(self):
        with tarfile.open(ARCHIVE) as archive:
            for member in archive.getmembers():
                self.assertTrue(member.name == 'mmcv-full-1.6.0' or
                                member.name.startswith('mmcv-full-1.6.0/'))
                self.assertNotIn('..', Path(member.name).parts)
                self.assertFalse(member.issym() or member.islnk())

    def test_version_cuda_source_and_original_build_flags(self):
        with tarfile.open(ARCHIVE) as archive:
            metadata = archive.extractfile('mmcv-full-1.6.0/PKG-INFO').read().decode()
            self.assertIn('Name: mmcv-full\n', metadata)
            self.assertIn('Version: 1.6.0\n', metadata)
            setup = archive.extractfile('mmcv-full-1.6.0/setup.py').read().decode()
            ast.parse(setup)
            self.assertIn("os.getenv('MMCV_WITH_OPS', '1')", setup)
            self.assertIn("extra_compile_args['cxx'] = ['-std=c++14']", setup)
            self.assertIn("extra_compile_args['nvcc'] += ['-std=c++14']", setup)
            self.assertIn('mmcv-full-1.6.0/mmcv/ops/csrc/pytorch/cuda/voxelization_cuda.cu',
                          archive.getnames())

    def test_manual_blocks_are_syntax_valid_without_running_commands(self):
        docs = ['docs/MMCV1.6.0_手动编译.md', 'docs/环境安装_手动_Python38.md']
        for name in docs:
            for block in re.findall(r'```bash\n(.*?)```', (ROOT / name).read_text(), re.S):
                result = subprocess.run(['bash', '-n'], input=block, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                for snippet in re.findall(r"python - <<'PY'\n(.*?)\nPY", block, re.S):
                    ast.parse(snippet)

    def test_manual_build_precedes_install_and_does_not_download_dependencies(self):
        text = (ROOT / 'docs/MMCV1.6.0_手动编译.md').read_text()
        self.assertLess(text.index('python -m pip wheel'), text.index('python -m pip install'))
        for token in ('--no-index', '--no-deps', '--no-build-isolation', 'MMCV_WITH_OPS=1',
                      'FORCE_CUDA=1', 'set -o pipefail', 'NINJA_STATUS='):
            self.assertIn(token, text)
        self.assertNotIn('pip uninstall', text)
        self.assertNotIn('bash scripts/build_mmcv_cu121.sh', text)


if __name__ == '__main__':
    unittest.main()
