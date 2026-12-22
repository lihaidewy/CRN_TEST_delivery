#!/usr/bin/env python3
"""Independently check runtime imports and, optionally, CUDA operators.

Report actual versions. Never install packages, pick a physical GPU, read scene
data or start training. Use CUDA_VISIBLE_DEVICES to select a GPU beforehand.
"""
from __future__ import annotations

import argparse
import importlib
from importlib import metadata
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / 'third_party' / 'mmdetection3d', ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def check_opencv_distribution(allow_missing=False):
    """Report cv2 distributions without treating package metadata as runtime failure."""
    found = {}
    for name in ('opencv-python', 'opencv-python-headless',
                 'opencv-contrib-python', 'opencv-contrib-python-headless'):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    if len(found) > 1:
        warnings.warn(
            'Multiple OpenCV distributions are installed: %s. cv2 already imported; '
            'continuing with runtime checks. If image operations fail, resolve the '
            'package overlap in this environment.' % found,
            RuntimeWarning,
        )
    elif not found and not allow_missing:
        warnings.warn(
            'No OpenCV distribution metadata found, although cv2 imported; '
            'continuing with runtime checks.',
            RuntimeWarning,
        )
    return found


def require(module):
    try:
        return importlib.import_module(module)
    except Exception as exc:
        raise RuntimeError('Cannot import %s: %s' % (module, exc)) from exc


def check_imports():
    numpy = require('numpy')
    cv2 = require('cv2')
    opencv_distributions = check_opencv_distribution()
    print('OpenCV distributions=%s' % (opencv_distributions or 'metadata unavailable'))
    print('NumPy=%s | OpenCV=%s' % (numpy.__version__, cv2.__version__))
    for name in ('pytorch_lightning', 'mmdet', 'mmseg', 'mmdet3d',
                 'numba', 'llvmlite', 'lyft_dataset_sdk', 'networkx',
                 'plyfile', 'skimage', 'trimesh', 'nuscenes'):
        require(name)
    mmcv = require('mmcv')
    require('mmcv.ops')
    # Test the actual interface, not a new round of hard version restrictions.
    if 'crn_probe' not in mmcv.Config(dict(crn_probe=1)).pretty_text:
        raise RuntimeError('MMCV Config formatting returned unexpected text.')
    print('MMCV=%s | Config formatting: PASS' % mmcv.__version__)
    require('ops.average_voxel_pooling_v2.average_voxel_pooling_ext')
    require('ops.voxel_pooling_v2.voxel_pooling_ext')
    print('Runtime and native-extension imports: PASS (not a CUDA execution test)')


def check_torch_cuda(torch, torchvision):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the selected Python environment/GPU allocation.')
    print('device=%s | capability=%s' %
          (torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)))
    boxes = torch.tensor([[0., 0., 1., 1.], [0., 0., 1., 1.]], device='cuda')
    scores = torch.tensor([0.9, 0.8], device='cuda')
    kept = torchvision.ops.nms(boxes, scores, 0.5)
    torch.cuda.synchronize()
    if kept.device.type != 'cuda' or kept.tolist() != [0]:
        raise RuntimeError('torchvision CUDA NMS returned unexpected indices.')
    print('torchvision CUDA NMS: PASS')


def check_native_cuda(torch):
    from mmcv.ops import Voxelization
    from ops.average_voxel_pooling_v2 import average_voxel_pooling
    from ops.voxel_pooling_v2 import voxel_pooling

    voxels, coords, counts = Voxelization(
        voxel_size=[1., 1., 1.], point_cloud_range=[0., 0., 0., 2., 2., 2.],
        max_num_points=4, max_voxels=(8, 8),
    )(torch.tensor([[0.25, 0.25, 0.25, 1.]], device='cuda'))
    torch.cuda.synchronize()
    if not voxels.is_cuda or coords.tolist() != [[0, 0, 0]] or counts.tolist() != [1]:
        raise RuntimeError('MMCV CUDA voxelization returned unexpected results.')
    print('MMCV CUDA voxelization: PASS')

    geom = torch.zeros((1, 1, 3), device='cuda', dtype=torch.int32)
    dims = torch.tensor([2, 2, 1], device='cuda', dtype=torch.int32)
    valid = torch.ones((1, 1, 1), device='cuda', dtype=torch.int32)
    for name, run in (
        ('voxel_pooling', lambda x: voxel_pooling(geom, x, dims)),
        ('average_voxel_pooling', lambda x: average_voxel_pooling(geom, x, valid, dims)[0]),
    ):
        feature = torch.ones((1, 1, 2), device='cuda', requires_grad=True)
        output = run(feature)
        torch.cuda.synchronize()
        if (tuple(output.shape) != (1, 2, 2, 2)
                or not torch.isfinite(output).all().item() or output.sum().item() <= 0):
            raise RuntimeError('%s CUDA forward returned unexpected output.' % name)
        output.sum().backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(feature.grad, torch.ones_like(feature))
        print('CRN %s CUDA forward/backward: PASS' % name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--imports-only', action='store_true',
                      help='Check imports/config formatting, without CUDA execution.')
    mode.add_argument('--torch-only', action='store_true',
                      help='Check Torch/torchvision CUDA NMS only.')
    args = parser.parse_args(argv)
    print('Python=%s | executable=%s' % (sys.version.split()[0], sys.executable))
    torch = require('torch')
    torchvision = require('torchvision')
    print('Torch=%s | torchvision=%s | Torch CUDA=%s' %
          (torch.__version__, torchvision.__version__, torch.version.cuda))
    if not args.torch_only:
        check_imports()
    if args.imports_only:
        print('[PASS] Import checks complete; CUDA execution was not tested.')
        return
    check_torch_cuda(torch, torchvision)
    if not args.torch_only:
        check_native_cuda(torch)
    print('[PASS] Requested environment/operator checks complete; no model training was run.')


if __name__ == '__main__':
    main()
