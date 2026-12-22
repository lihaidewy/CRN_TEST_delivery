"""Shared dataset and detection-loss methods; no model, evaluator or directory creation."""
from functools import partial

import torch
from pytorch_lightning.core import LightningModule
from datasets.nusc_det_dataset import NuscDatasetRadarDet, collate_fn
from utils.torch_dist import synchronize


class SceneLightningModel(LightningModule):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.class_names = ['car']
        self.img_conf = dict(img_mean=[123.675, 116.28, 103.53],
                             img_std=[58.395, 57.12, 57.375], to_rgb=True)
        self.rda_aug_conf = dict(N_sweeps=1, N_use=1, drop_ratio=0.1)
        self.data_use_cbgs = False
        self.load_interval = 1
        self.num_sweeps = 1
        self.sweep_idxes = []
        self.key_idxes = []
        self.return_image = True
        self.return_depth = True
        self.return_radar_pv = True
        self.data_return_depth = True
        self.remove_z_axis = True
        self.radar_pv_path = 'radar_pv_filter'
        self.radar_pv_num_features = 7
        self.downsample_factor = 16

    def lr_scheduler_step(self,scheduler,optimizer_idx,metric):
        scheduler.step()

    def train_dataloader(self):
        train_dataset = NuscDatasetRadarDet(
            ida_aug_conf=self.ida_aug_conf,
            bda_aug_conf=self.bda_aug_conf,
            rda_aug_conf=self.rda_aug_conf,
            img_backbone_conf=self.backbone_img_conf,
            classes=self.class_names,
            data_root=self.data_root,
            info_paths=self.train_info_paths,
            is_train=True,
            use_cbgs=self.data_use_cbgs,
            img_conf=self.img_conf,
            load_interval=self.load_interval,
            num_sweeps=self.num_sweeps,
            sweep_idxes=self.sweep_idxes,
            key_idxes=self.key_idxes,
            return_image=self.return_image,
            return_depth=self.return_depth,
            return_radar_pv=self.return_radar_pv,
            remove_z_axis=self.remove_z_axis,
            depth_path='depth_gt',
            radar_pv_path=self.radar_pv_path,
            radar_pv_num_features=self.radar_pv_num_features,
            max_radar_points_pv=getattr(self, 'max_radar_points_pv', 1536),
            radar_signal_mean=getattr(self, 'radar_signal_mean', 4.783),
            radar_signal_std=getattr(self, 'radar_signal_std', 7.576),
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.batch_size_per_device,
            # num_workers=4,
            num_workers=getattr(self, 'num_workers', 0),
            drop_last=True,
            shuffle=False,
            collate_fn=partial(collate_fn,
                               is_return_image=self.return_image,
                               is_return_depth=self.return_depth,
                               is_return_radar_pv=self.return_radar_pv),
            sampler=None,
        )
        return train_loader

    def val_dataloader(self):
        val_dataset = NuscDatasetRadarDet(
            ida_aug_conf=self.ida_aug_conf,
            bda_aug_conf=self.bda_aug_conf,
            rda_aug_conf=self.rda_aug_conf,
            img_backbone_conf=self.backbone_img_conf,
            classes=self.class_names,
            data_root=self.data_root,
            info_paths=self.val_info_paths,
            is_train=False,
            img_conf=self.img_conf,
            load_interval=self.load_interval,
            num_sweeps=self.num_sweeps,
            sweep_idxes=self.sweep_idxes,
            key_idxes=self.key_idxes,
            return_image=self.return_image,
            return_depth=self.return_depth,
            return_radar_pv=self.return_radar_pv,
            remove_z_axis=self.remove_z_axis,
            radar_pv_path=self.radar_pv_path,
            radar_pv_num_features=self.radar_pv_num_features,
            max_radar_points_pv=getattr(self, 'max_radar_points_pv', 1536),
            radar_signal_mean=getattr(self, 'radar_signal_mean', 4.783),
            radar_signal_std=getattr(self, 'radar_signal_std', 7.576),
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.batch_size_per_device,
            num_workers=getattr(self, 'num_workers', 0),
            shuffle=False,
            collate_fn=partial(collate_fn,
                               is_return_image=self.return_image,
                               is_return_depth=self.return_depth,
                               is_return_radar_pv=self.return_radar_pv),
            sampler=None,
        )
        return val_loader

    def test_dataloader(self):
        return self.predict_dataloader()

    def predict_dataloader(self):
        predict_dataset = NuscDatasetRadarDet(
            ida_aug_conf=self.ida_aug_conf,
            bda_aug_conf=self.bda_aug_conf,
            rda_aug_conf=self.rda_aug_conf,
            img_backbone_conf=self.backbone_img_conf,
            classes=self.class_names,
            data_root=self.data_root,
            info_paths=getattr(self, 'predict_info_paths', self.val_info_paths),
            is_train=False,
            img_conf=self.img_conf,
            load_interval=self.load_interval,
            num_sweeps=self.num_sweeps,
            sweep_idxes=self.sweep_idxes,
            key_idxes=self.key_idxes,
            return_image=self.return_image,
            return_depth=self.return_depth,
            return_radar_pv=self.return_radar_pv,
            remove_z_axis=self.remove_z_axis,
            radar_pv_path=self.radar_pv_path,
            radar_pv_num_features=self.radar_pv_num_features,
            max_radar_points_pv=getattr(self, 'max_radar_points_pv', 1536),
            radar_signal_mean=getattr(self, 'radar_signal_mean', 4.783),
            radar_signal_std=getattr(self, 'radar_signal_std', 7.576),
        )
        predict_loader = torch.utils.data.DataLoader(
            predict_dataset,
            batch_size=self.batch_size_per_device,
            num_workers=getattr(self, 'num_workers', 0),
            shuffle=False,
            collate_fn=partial(collate_fn,
                               is_return_image=self.return_image,
                               is_return_depth=self.return_depth,
                               is_return_radar_pv=self.return_radar_pv),
            sampler=None,
        )
        return predict_loader

    def _load_optional_init_checkpoint(self, checkpoint_path) -> None:
        """Load compatible non-spatial weights, or intentionally start fresh."""
        if not checkpoint_path.exists():
            print(f'[Dynamic scene] No transfer checkpoint at {checkpoint_path}; training from scratch.')
            return
        source_state = torch.load(checkpoint_path, map_location='cpu')['state_dict']
        target_state = self.state_dict()
        excluded = {
            'model.backbone_img.voxel_size', 'model.backbone_img.voxel_coord',
            'model.backbone_img.voxel_num', 'model.backbone_img.frustum',
            'model.fuser.ref_2d', 'model.fuser.positional_encoding.row_embed.weight',
            'model.fuser.positional_encoding.col_embed.weight',
        }
        compatible = {
            key: value for key, value in source_state.items()
            if key in target_state and key not in excluded and value.shape == target_state[key].shape
        }
        missing, unexpected = self.load_state_dict(compatible, strict=False)
        unexpected_missing = set(missing) - excluded
        if unexpected or unexpected_missing:
            raise RuntimeError(f'Unexpected transfer mismatch: missing={sorted(unexpected_missing)}, '
                               f'unexpected={unexpected}')
        print(f'[Dynamic scene] Loaded {len(compatible)} compatible tensors from {checkpoint_path}.')

    def training_step(self, batch, batch_idx=0):
        if self.global_rank == 0:
            for group in self.trainer.optimizers[0].param_groups:
                self.log('learning_rate', group['lr'])
        sweep_imgs, mats, _, gt_boxes_3d, gt_labels_3d, _, _, pts_pv = batch
        if torch.cuda.is_available():
            sweep_imgs = sweep_imgs.cuda()
            mats = {key: value.cuda() for key, value in mats.items()}
            pts_pv = pts_pv.cuda()
            gt_boxes_3d = [box.cuda() for box in gt_boxes_3d]
            gt_labels_3d = [label.cuda() for label in gt_labels_3d]
        predictions, _ = self(sweep_imgs, mats, pts_pv=pts_pv, is_train=True)
        targets = self.model.get_targets(gt_boxes_3d, gt_labels_3d)
        loss_detection, loss_heatmap, loss_bbox = self.model.loss(targets, predictions)
        zero = loss_detection.new_zeros(())
        self.log('train/total', loss_detection)
        self.log('train/detection', loss_detection)
        self.log('train/heatmap', loss_heatmap)
        self.log('train/bbox', loss_bbox)
        self.log('train/depth', zero)
        return loss_detection

    def validation_step(self, batch, batch_idx):
        """Validation counterpart of the no-explicit-depth-loss objective."""
        sweep_imgs, mats, _, gt_boxes_3d, gt_labels_3d, _, _, pts_pv = batch
        if torch.cuda.is_available():
            sweep_imgs = sweep_imgs.cuda()
            mats = {key: value.cuda() for key, value in mats.items()}
            pts_pv = pts_pv.cuda()
            gt_boxes_3d = [box.cuda() for box in gt_boxes_3d]
            gt_labels_3d = [label.cuda() for label in gt_labels_3d]
        with torch.no_grad():
            predictions, _ = self(sweep_imgs, mats, pts_pv=pts_pv, is_train=True)
            targets = self.model.get_targets(gt_boxes_3d, gt_labels_3d)
            loss_detection, loss_heatmap, loss_bbox = self.model.loss(targets, predictions)
        return loss_detection, loss_heatmap, loss_bbox, loss_detection.new_zeros(())

    def forward(self, sweep_imgs, mats, is_train=False, **inputs):
        return self.model(sweep_imgs, mats, sweep_ptss=inputs['pts_pv'], is_train=is_train)

    def validation_epoch_end(self, validation_step_outputs):
        detection_losses = list()
        heatmap_losses = list()
        bbox_losses = list()
        depth_losses = list()
        for validation_step_output in validation_step_outputs:
            detection_losses.append(validation_step_output[0])
            heatmap_losses.append(validation_step_output[1])
            bbox_losses.append(validation_step_output[2])
            depth_losses.append(validation_step_output[3])
        synchronize()

        self.log('val/detection', torch.mean(torch.stack(detection_losses)), on_epoch=True)
        self.log('val/heatmap', torch.mean(torch.stack(heatmap_losses)), on_epoch=True)
        self.log('val/bbox', torch.mean(torch.stack(bbox_losses)), on_epoch=True)
        self.log('val/depth', torch.mean(torch.stack(depth_losses)), on_epoch=True)


