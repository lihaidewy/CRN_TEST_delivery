# CRN_TEST_delivery

CRN 相机—雷达融合检测项目。环境、数据预处理、检查、训练、评估相互独立，直接执行对应 Python 程序，不使用总控向导或一键安装器。

## 环境基准

Quadro RTX 4000、Python 3.8、系统 CUDA Toolkit 11.7、Torch 1.11.0、torchvision 0.12.0、MMCV 1.6.0、NumPy 1.23.5。默认复用目标机原有核心环境和已编译 MMCV 算子；补充依赖以 environment/requirements_py38.txt 为准，根 requirements.txt 只转发到同一清单。

MMCV 需要重建时可以从随项目提供的 1.6.0 源码手动编译，CRN pooling 扩展单独构建。不自动升级或重装核心环境。

## 按环节操作

首次使用请按 [完整运行说明](运行说明文档.md) 操作。下表是各环节的详细参考，不需要重复执行相同安装步骤。

| 环节 | 说明 | 主要入口 |
|---|---|---|
| 环境安装 | [环境说明](docs/环境安装_手动_Python38.md) | 手动命令；setup.py 构建 CRN 扩展 |
| 数据预处理 | [预处理说明](docs/数据预处理_手动.md) | scripts/data/merge_radar_txt.py、scene_preprocess_interface.py |
| 检查（按需） | [检查说明](docs/检查_手动.md) | 环境、投影、dataloader / GPU 前向独立运行 |
| 训练 | [训练说明](docs/训练_手动.md) | exps/det/CRN_scene_dynamic.py |
| 评估 | [评估说明](docs/评估_手动.md) | scripts/evaluation/eval_scene.py |

可选的 [MMCV 1.6.0 手动编译](docs/MMCV1.6.0_手动编译.md) 不属于每次运行的必经步骤。检查也不是训练的状态门槛；各程序只校验自身需要的输入。

## 场景模板

- configs/scene_template.json：单 case。
- configs/scene_multicase_template.json：按完整 case 分配 train/val/test。
- configs/scene_multicase_within_case_template.json：每 case 内按时间顺序划分训练/测试。

复制模板后填写实际数据路径、标定和训练参数；模板中的 S3 标定值只是示例，不代表新场景实测值。默认不使用 SNR，评估默认不启用跟踪。

原始数据需另行准备，mmdet3d 第三方源码必须保留。预训练权重、大型离线包是否纳入最终交付另行确认，不因仍在工作目录中就视为必需依赖。

旧安装、旧向导、历史场景实验与专项测试已移出正式源码，保存在交付目录外的开发备份。正式使用以当前运行说明和分环节参考为准。
