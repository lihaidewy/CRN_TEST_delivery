"""Fixed CRN architecture; scene-dependent geometry is applied by CRNDynamicScene.

Each call creates fresh dictionaries. No Torch, historical experiment or paths
are imported here. The six detection tasks are retained for weight compatibility.
"""

from pathlib import Path


RESNET50_IMAGENET_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / 'pretrained' / 'imagenet' / 'resnet50-0676ba61.pth'
)


def base_model_configs():
    ida_aug_conf = {
        'resize_lim': (0.36, 0.38),
        'final_dim': (384, 1408),
        'rot_lim': (0., 0.),
        'H': 2160,
        'W': 3840,
        'rand_flip': True,
        'bot_pct_lim': (0.0, 0.0),
        'cams': ['CAM_FRONT'],
        'Ncams': 1,
    }
    bda_aug_conf = {
        'rot_ratio': 1.0,
        'rot_lim': (-5.0, 5.0),
        'scale_lim': (0.9, 1.1),
        'flip_dx_ratio': 0.5,
        'flip_dy_ratio': 0.5
    }
    backbone_img_conf = {
        'x_bound': [0.0, 240.0, 0.5],
        'y_bound': [-25.6, 25.6, 0.4],
        'z_bound': [-2, 6, 8],
        'd_bound': [2.0, 242.0, 2.0],
        'final_dim': (384, 1408),
        'downsample_factor': 16,
        'img_backbone_conf': dict(
            type='ResNet',
            depth=50,
            frozen_stages=0,
            out_indices=[0, 1, 2, 3],
            norm_eval=False,
            init_cfg=dict(type='Pretrained', checkpoint=str(RESNET50_IMAGENET_CHECKPOINT)),
        ),
        'img_neck_conf': dict(
            type='SECONDFPN',
            in_channels=[256, 512, 1024, 2048],
            upsample_strides=[0.25, 0.5, 1, 2],
            out_channels=[128, 128, 128, 128],
        ),
        'depth_net_conf':
            dict(in_channels=512, mid_channels=256),
        'radar_view_transform': True,
        'camera_aware': False,
        'output_channels': 80,
    }
    backbone_pts_conf = {
        'pts_voxel_layer': dict(
            max_num_points=8,
            voxel_size=[8, 1.0, 2.0],
            point_cloud_range=[0, 2.0, 0, 1408, 242.0, 2],
            max_voxels=(768, 1024)
        ),
        'pts_voxel_encoder': dict(
            type='PillarFeatureNet',
            in_channels=5,
            feat_channels=[32, 64],
            with_distance=False,
            with_cluster_center=False,
            with_voxel_center=True,
            voxel_size=[8, 1.0, 2.0],
            point_cloud_range=[0, 2.0, 0, 1408, 242.0, 2],
            norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
            legacy=True
        ),
        'pts_middle_encoder': dict(
            type='PointPillarsScatter',
            in_channels=64,
            output_shape=(240, 176)
        ),
        'pts_backbone': dict(
            type='SECOND',
            in_channels=64,
            out_channels=[64, 128, 256],
            layer_nums=[3, 5, 5],
            layer_strides=[1, 2, 2],
            norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
            conv_cfg=dict(type='Conv2d', bias=True, padding_mode='reflect')
        ),
        'pts_neck': dict(
            type='SECONDFPN',
            in_channels=[64, 128, 256],
            out_channels=[128, 128, 128],
            upsample_strides=[0.5, 1, 2],
            norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
            upsample_cfg=dict(type='deconv', bias=False),
            use_conv_for_no_stride=True
        ),
        'occupancy_init': 0.01,
        'out_channels_pts': 80,
    }
    fuser_conf = {
        'img_dims': 80,
        'pts_dims': 80,
        'embed_dims': 128,
        'num_layers': 6,
        'num_heads': 4,
        'bev_shape': (128, 480),
    }
    head_conf = {
        'bev_backbone_conf': dict(
            type='ResNet',
            in_channels=128,
            depth=18,
            num_stages=3,
            strides=(1, 2, 2),
            dilations=(1, 1, 1),
            out_indices=[0, 1, 2],
            norm_eval=False,
            base_channels=160,
        ),
        'bev_neck_conf': dict(
            type='SECONDFPN',
            in_channels=[128, 160, 320, 640],
            upsample_strides=[1, 2, 4, 8],
            out_channels=[64, 64, 64, 64]
        ),
        'tasks': [
            dict(num_class=1, class_names=['car']),
            dict(num_class=2, class_names=['truck', 'construction_vehicle']),
            dict(num_class=2, class_names=['bus', 'trailer']),
            dict(num_class=1, class_names=['barrier']),
            dict(num_class=2, class_names=['motorcycle', 'bicycle']),
            dict(num_class=2, class_names=['pedestrian', 'traffic_cone']),
        ],
        'common_heads': dict(
            reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
        'bbox_coder': dict(
            type='CenterPointBBoxCoder',
            post_center_range=[-10.0, -35.6, -10.0, 260.0, 35.6, 10.0],
            max_num=500,
            score_threshold=0.1,
            out_size_factor=1,
            voxel_size=[0.5, 0.4, 8],
            pc_range=[0.0, -25.6, -2.0, 240.0, 25.6, 6.0],
            code_size=9,
        ),
        'train_cfg': dict(
            point_cloud_range=[0.0, -25.6, -2.0, 240.0, 25.6, 6.0],
            grid_size=[480, 128, 1],
            voxel_size=[0.5, 0.4, 8],
            out_size_factor=1,
            dense_reg=1,
            gaussian_overlap=0.1,
            max_objs=500,
            min_radius=2,
            code_weights=[4.0, 2.0, 0.5, 1.5, 1.5, 0.5, 3.0, 3.0, 0.2, 0.2],
        ),
        'test_cfg': dict(
            post_center_limit_range=[-10.0, -35.6, -10.0, 260.0, 35.6, 10.0],
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[9, 14, 12, 2, 1.0, 0.5],
            score_threshold=0.01,
            out_size_factor=1,
            voxel_size=[0.5, 0.4, 8],
            nms_type='circle',
            pre_max_size=1000,
            post_max_size=150,
            nms_thr=0.2,
        ),
        'in_channels': 256,
        'loss_cls': dict(type='GaussianFocalLoss', reduction='mean'),
        'loss_bbox': dict(type='SmoothL1Loss', beta=0.05, reduction='mean', loss_weight=0.5),
        'gaussian_overlap': 0.1,
        'min_radius': 2,
    }
    return {'ida_aug_conf': ida_aug_conf, 'bda_aug_conf': bda_aug_conf, 'backbone_img_conf': backbone_img_conf, 'backbone_pts_conf': backbone_pts_conf, 'fuser_conf': fuser_conf, 'head_conf': head_conf}

