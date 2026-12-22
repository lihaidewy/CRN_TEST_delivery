"""Configuration-driven CRN experiment for a static roadside scene.

Run this file with ``--config /absolute/path/scene.json`` to train directly.
The environment-variable config fallback is retained for legacy callers only.
Training, evaluation and smoke pass the configuration explicitly.
"""

from __future__ import annotations

import os
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT / 'third_party' / 'mmdetection3d', PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Parse --help/config before loading Torch/CUDA. The model is imported once
# by its canonical package name when the in-process training driver needs it.
if __name__ == '__main__':
    from exps.scene_training import main
    main()
    raise SystemExit(0)

import torch
from mmcv.runner import build_optimizer
from torch.optim.lr_scheduler import MultiStepLR

from config.scene_config import load_scene_config
from config.model_config import base_model_configs
from exps.scene_model import SceneLightningModel


def build_network(backbone_img_conf, backbone_pts_conf, fuser_conf, head_conf):
    from models.camera_radar_net_det import CameraRadarNetDet
    return CameraRadarNetDet(backbone_img_conf, backbone_pts_conf, fuser_conf, head_conf)


SCENE_CONFIG_ENV = 'CRN_SCENE_CONFIG'


class CRNDynamicScene(SceneLightningModel):
    """CRN whose spatial geometry and paths come from one scene config."""

    def __init__(self, *args, **kwargs) -> None:
        config_path = kwargs.pop('scene_config', None) or os.environ.get(SCENE_CONFIG_ENV)
        skip_scene_init = kwargs.pop('skip_scene_init', None)
        if skip_scene_init is None:
            skip_scene_init = os.environ.get('CRN_SKIP_SCENE_INIT', '0') == '1'
        build_model = kwargs.pop('build_model', True)
        requested_output = kwargs.get('default_root_dir')
        if not config_path:
            raise RuntimeError(
                'Provide scene_config when constructing the model or run this file with --config.')
        self.scene = load_scene_config(config_path)
        self.scene.validate_prepared()
        requested_batch = kwargs.get('batch_size_per_device')

        super().__init__(*args, **kwargs)
        for name, value in base_model_configs().items():
            setattr(self, name, value)
        cfg, derived = self.scene.raw, self.scene.derived
        training = cfg['training']

        self.data_root = str(self.scene.data_root)
        self.train_info_paths = [str(self.scene.info_path_for('train'))]
        self.val_info_paths = [str(self.scene.info_path_for('val'))]
        self.predict_info_paths = [str(self.scene.info_path_for('test'))]
        self.default_root_dir = str(requested_output or (self.scene.output_root / 'training'))
        self.batch_size_per_device = int(requested_batch or training['batch_size'])
        self.num_workers = int(training['num_workers'])
        self.max_radar_points_pv = int(cfg['model']['max_radar_points_pv'])
        radar_signal = self.scene.radar_signal_parameters(require_auto=True)
        self.radar_signal_type = str(radar_signal['type'])
        self.radar_signal_normalization = str(radar_signal['normalization'])
        self.radar_signal_mean = float(radar_signal['mean'])
        self.radar_signal_std = float(radar_signal['std'])
        self.radar_signal_count = radar_signal['count']

        camera = cfg['calibration']['camera']
        final_h, final_w = derived['final_dim']
        ida = cfg['model']['image_augmentation']
        bda = cfg['model']['bev_augmentation']
        self.ida_aug_conf.update(
            resize_lim=tuple(float(v) for v in ida['resize_lim']),
            final_dim=(final_h, final_w),
            rot_lim=tuple(float(v) for v in ida['rotation_deg']),
            H=int(camera['image_height']),
            W=int(camera['image_width']),
            rand_flip=bool(ida['random_flip']),
            bot_pct_lim=tuple(float(v) for v in ida['bottom_crop_fraction']),
            cams=['CAM_FRONT'],
            Ncams=1,
        )
        self.bda_aug_conf.update(
            rot_ratio=float(bda['rotation_probability']),
            rot_lim=tuple(float(v) for v in bda['rotation_deg']),
            scale_lim=tuple(float(v) for v in bda['scale']),
            flip_dx_ratio=float(bda['flip_x_probability']),
            flip_dy_ratio=float(bda['flip_y_probability']),
        )

        self.backbone_img_conf.update(
            x_bound=derived['x_bound'],
            y_bound=derived['y_bound'],
            z_bound=derived['z_bound'],
            d_bound=derived['d_bound'],
            final_dim=(final_h, final_w),
        )

        pv_voxel_size = derived['pv_voxel_size']
        pv_range = derived['pv_point_cloud_range']
        self.backbone_pts_conf['pts_voxel_layer'].update(
            voxel_size=pv_voxel_size,
            point_cloud_range=pv_range,
        )
        self.backbone_pts_conf['pts_voxel_encoder'].update(
            voxel_size=pv_voxel_size,
            point_cloud_range=pv_range,
        )
        self.backbone_pts_conf['pts_middle_encoder']['output_shape'] = tuple(
            derived['pv_output_shape'])
        self.fuser_conf['bev_shape'] = tuple(derived['bev_shape'])

        margin = float(cfg['model'].get('post_center_margin_m', 10.0))
        x_min, y_min, z_min, x_max, y_max, z_max = derived['pc_range']
        post_range = [
            x_min - margin, y_min - margin, z_min - margin,
            x_max + margin, y_max + margin, z_max + margin,
        ]
        self.head_conf['bbox_coder'].update(
            post_center_range=post_range,
            voxel_size=derived['voxel_size'],
            pc_range=derived['pc_range'],
        )
        self.head_conf['train_cfg'].update(
            point_cloud_range=derived['pc_range'],
            grid_size=derived['grid_size'],
            voxel_size=derived['voxel_size'],
        )
        self.head_conf['test_cfg'].update(
            post_center_limit_range=post_range,
            voxel_size=derived['voxel_size'],
        )

        self.dbound = self.backbone_img_conf['d_bound']
        self.depth_channels = derived['depth_bins']
        init_checkpoint = self.scene.init_checkpoint
        if build_model:
            # Full weights will be loaded for resume/evaluation/initialization.
            # Avoid downloading ImageNet weights that would immediately be replaced.
            if skip_scene_init or init_checkpoint is not None:
                self.backbone_img_conf['img_backbone_conf']['init_cfg'] = None
            self.model = build_network(
                self.backbone_img_conf, self.backbone_pts_conf,
                self.fuser_conf, self.head_conf)

        if not build_model:
            print('[Dynamic scene] Dataloader only: no network or checkpoint is loaded.')
        elif skip_scene_init:
            print('[Dynamic scene] Initialization checkpoint loading is deferred to Lightning resume/evaluation.')
        elif init_checkpoint is None:
            print(f'[Dynamic scene] {self.scene.scene_id}: training from scratch.')
        else:
            if not init_checkpoint.is_file():
                raise FileNotFoundError(
                    f'Configured initialization checkpoint does not exist: {init_checkpoint}')
            init_state = torch.load(init_checkpoint, map_location='cpu')
            self.validate_checkpoint_radar_signal(init_state, purpose='initialization')
            self._load_optional_init_checkpoint(init_checkpoint)

        self.dynamic_learning_rate = float(training['learning_rate'])
        self.dynamic_weight_decay = float(training['weight_decay'])
        self.dynamic_milestone_ratios = tuple(float(v) for v in training['lr_milestone_ratios'])
        self.dynamic_lr_gamma = float(training['lr_gamma'])
        print(
            f'[Dynamic scene] scene={self.scene.scene_id}; image={final_h}x{final_w}; '
            f'BEV={derived["bev_shape"][0]}x{derived["bev_shape"][1]}; '
            f'depth_bins={derived["depth_bins"]}; '
            f'radar_signal={self.radar_signal_type} '
            f'(mode={self.radar_signal_normalization}, mean={self.radar_signal_mean:.6g}, '
            f'std={self.radar_signal_std:.6g}, count={self.radar_signal_count}).')

    def _radar_signal_checkpoint_metadata(self) -> dict:
        return {
            'type': self.radar_signal_type,
            'normalization': self.radar_signal_normalization,
            'mean': self.radar_signal_mean,
            'std': self.radar_signal_std,
        }

    def validate_checkpoint_radar_signal(self, checkpoint: dict, purpose: str) -> None:
        saved = checkpoint.get('crn_radar_signal')
        if saved is None:
            if (self.radar_signal_type == 'none' and purpose == 'resume'):
                raise ValueError(
                    'Cannot resume a no-SNR run from a checkpoint without radar-feature '
                    'metadata; use it only as an initialization checkpoint or evaluation input.')
            print(
                f'[Dynamic scene] WARNING: {purpose} checkpoint predates radar-signal metadata; '
                'compatibility cannot be verified. This is allowed only for legacy/model initialization.')
            return
        current = self._radar_signal_checkpoint_metadata()
        if saved.get('type') != current['type']:
            if current['type'] == 'none' and purpose in ('evaluation', 'initialization'):
                print(
                    f'[Dynamic scene] WARNING: {purpose} checkpoint was trained with radar '
                    f'signal feature={saved.get("type")!r}; the current scene fixes that '
                    'input channel to zero. Evaluation may be affected; initialization must '
                    'be followed by training/fine-tuning with the current input mode.')
                return
            raise ValueError(
                f'{purpose} checkpoint radar feature={saved.get("type")!r}, '
                f'but scene feature={current["type"]!r}.')
        for key in ('mean', 'std'):
            if not math.isclose(float(saved[key]), float(current[key]), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f'{purpose} checkpoint radar {key}={saved[key]}, but scene uses '
                    f'{current[key]}. Use the training statistics stored with that checkpoint.')

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint['crn_radar_signal'] = self._radar_signal_checkpoint_metadata()

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self.validate_checkpoint_radar_signal(checkpoint, purpose='resume')

    def configure_optimizers(self):
        max_epochs = int(getattr(self.trainer, 'max_epochs', self.scene.raw['training']['epochs']))
        if max_epochs < 3:
            raise ValueError('max_epochs must be at least 3.')
        first_ratio, second_ratio = self.dynamic_milestone_ratios
        first = max(1, round(max_epochs * first_ratio))
        second = min(max(first + 1, round(max_epochs * second_ratio)), max_epochs - 1)
        optimizer = build_optimizer(self.model, {
            'type': 'AdamW',
            'lr': self.dynamic_learning_rate,
            'weight_decay': self.dynamic_weight_decay,
        })
        print(
            f'[Dynamic scene] AdamW lr={self.dynamic_learning_rate:g}, '
            f'weight_decay={self.dynamic_weight_decay:g}; milestones=[{first}, {second}], '
            f'gamma={self.dynamic_lr_gamma:g}.')
        scheduler = MultiStepLR(
            optimizer, milestones=[first, second], gamma=self.dynamic_lr_gamma)
        return [optimizer], [scheduler]


