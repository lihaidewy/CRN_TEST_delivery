# 初始化权重

`imagenet/resnet50-0676ba61.pth` 是 torchvision 0.12.0 对应的 ResNet-50 ImageNet 初始化权重，
供从头训练初始化图像骨干。它与下面的 CRN 场景任务 checkpoint 是不同文件、不同用途；不要互相替换。
模型配置使用项目内路径 `pretrained/imagenet/resnet50-0676ba61.pth`，不需要目标机联网下载。
重新下载时应核对 SHA-256：见同目录 `imagenet/resnet50-0676ba61.pth.sha256`。

本机归档另含历史 S3 权重 s3_full_512h_epoch23_step13392.ckpt。Git 源码快照不含上述权重。
如需从已有 CRN 权重微调，请自行准备兼容的任务 checkpoint，并在场景配置的
`training.init_checkpoint` 中填写其路径；从头训练时设为 `null`。
