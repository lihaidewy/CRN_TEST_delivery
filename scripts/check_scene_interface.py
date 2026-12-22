#!/usr/bin/env python3
"""Independently inspect one real scene configuration and raw/prepared inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.scene_config import load_scene_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prepared', action='store_true',
                        help='Check prepared indices/manifest instead of raw input paths.')
    args = parser.parse_args(argv)
    scene = load_scene_config(args.config)
    if args.prepared:
        scene.validate_prepared()
    else:
        scene.validate_raw_inputs()
    geometry = scene.derived
    print('scene=%s | config=%s' % (scene.scene_id, scene.path))
    print('model image HxW=%s | BEV HxW=%s | depth bins=%s' %
          (geometry['final_dim'], geometry['bev_shape'], geometry['depth_bins']))
    print('prepared data=%s' % scene.data_root)
    if args.prepared:
        for split in ('train', 'val', 'test', 'all'):
            print('  %s: %s' % (split, scene.info_path_for(split)))
    print('[PASS] %s checks complete; no data or readiness state was written.' %
          ('Prepared-data' if args.prepared else 'Raw-data/configuration'))


if __name__ == '__main__':
    main()
