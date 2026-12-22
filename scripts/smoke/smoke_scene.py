#!/usr/bin/env python3
"""Check one prepared training batch and optionally one GPU forward; never train."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT / 'third_party' / 'mmdetection3d', PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config.scene_config import load_scene_config


def load_runtime():
    import torch
    from exps.det.CRN_scene_dynamic import CRNDynamicScene
    return torch, CRNDynamicScene


def ensure_finite(value, torch):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all().item():
            raise RuntimeError('Model forward contains NaN or Inf.')
    elif isinstance(value, dict):
        for item in value.values():
            ensure_finite(item, torch)
    elif isinstance(value, (tuple, list)):
        for item in value:
            ensure_finite(item, torch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--forward', action='store_true', help='Also run one CUDA forward.')
    args = parser.parse_args(argv)
    scene = load_scene_config(args.config)
    scene.validate_prepared()
    torch, model_class = load_runtime()
    if args.forward and not torch.cuda.is_available():
        raise RuntimeError('--forward requires a visible CUDA GPU.')
    model = model_class(
        scene_config=str(scene.path), skip_scene_init=True,
        build_model=args.forward, batch_size_per_device=1)
    batch = next(iter(model.train_dataloader()))

    sweep_imgs, mats, _, gt_boxes, gt_labels, _, depth_labels, pts_pv = batch
    print('[PASS] configured dataloader')
    print('  images:', tuple(sweep_imgs.shape))
    print('  radar PV:', tuple(pts_pv.shape))
    print('  depth labels:', tuple(depth_labels.shape))
    print('  GT boxes:', tuple(gt_boxes[0].shape), 'labels:', tuple(gt_labels[0].shape))
    print('  matrix keys:', sorted(mats))
    if not args.forward:
        print('[INFO] GPU model forward was not requested.')
        return

    model.model.cuda().eval()
    sweep_imgs = sweep_imgs.cuda().half()
    pts_pv = pts_pv.cuda().float()
    mats = {key: value.cuda().float() for key, value in mats.items()}
    # CUDA AMP spelling supported by the target Torch 1.11.
    with torch.no_grad(), torch.cuda.amp.autocast():
        predictions, depth_logits = model.model(
            sweep_imgs, mats, sweep_ptss=pts_pv, is_train=True)
    torch.cuda.synchronize()
    ensure_finite((predictions, depth_logits), torch)
    print('[PASS] configured camera-radar GPU forward (not a training/backward test)')
    print('  depth logits:', tuple(depth_logits.shape))
    for task_index, task_levels in enumerate(predictions):
        for level_index, heads in enumerate(task_levels):
            shapes = ', '.join('%s=%s' % (name, tuple(value.shape))
                               for name, value in heads.items())
            print('  task %s, level %s: %s' % (task_index, level_index, shapes))


if __name__ == '__main__':
    main()
