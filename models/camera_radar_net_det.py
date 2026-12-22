"""Core CRN: radar pillar encoder -> image/radar view transform -> fusion -> detection."""
from __future__ import annotations

import mmcv
from torch import nn

from layers.backbones.rvt_lss_fpn import RVTLSSFPN
from layers.backbones.pts_backbone import PtsBackbone
from layers.fuser.multimodal_feature_aggregation import MFAFuser
from layers.heads.bev_depth_head_det import BEVDepthHead

logger = mmcv.utils.get_logger('mmdet')
logger.setLevel('WARNING')

__all__ = ['CameraRadarNetDet']


class CameraRadarNetDet(nn.Module):
    """CRN detection network, retaining the original child-module names."""

    def __init__(self, backbone_img_conf, backbone_pts_conf, fuser_conf, head_conf):
        super().__init__()
        self.backbone_img = RVTLSSFPN(**backbone_img_conf)
        self.backbone_pts = PtsBackbone(**backbone_pts_conf)
        self.fuser = MFAFuser(**fuser_conf)
        self.head = BEVDepthHead(**head_conf)
        self.radar_view_transform = backbone_img_conf['radar_view_transform']

    def forward(self, sweep_imgs, mats_dict, sweep_ptss=None, is_train=False):
        ptss_context, ptss_occupancy, _ = self.backbone_pts(sweep_ptss)
        if is_train:
            feats, depth, _ = self.backbone_img(
                sweep_imgs, mats_dict, ptss_context, ptss_occupancy, return_depth=True)
        else:
            feats, _ = self.backbone_img(sweep_imgs, mats_dict, ptss_context, ptss_occupancy)
        fused, _ = self.fuser(feats)
        preds, _ = self.head(fused)
        return (preds, depth) if is_train else preds

    def get_targets(self, gt_boxes, gt_labels):
        return self.head.get_targets(gt_boxes, gt_labels)

    def loss(self, targets, preds_dicts):
        return self.head.loss(targets, preds_dicts)

    def get_bboxes(self, preds_dicts, img_metas=None, img=None, rescale=False):
        return self.head.get_bboxes(preds_dicts, img_metas, img, rescale)

