# CRN_TEST_delivery

CRN 相机—雷达融合检测项目。环境、数据预处理、检查、训练、评估相互独立，直接执行对应 Python 程序，不使用总控向导或一键安装器。

## RTX 5060 本机归档

本机环境已更名为 `crn`，运行 `conda activate crn` 激活。原环境名为 crn_s3_test，Python 3.10.21、Torch 2.12.0.dev20260408+cu128、MMCV 1.7.2、NumPy 1.26.4。请先阅读[运行说明](运行说明文档.md)。归档根目录的 crn_s3_test.tar 用于在 Linux x86_64 / WSL2 恢复已安装环境。environment.yml 是版本记录，含开发版依赖，无法保证在线重建。

本地归档项目包含 8 帧 case1 样例、ImageNet 初始化权重和 S3 场景权重。只检出 Git 时需另备这些资源。MMCV 源码包和测试参考文件随 Git 提供。测试样例只用于验证流程。历史 Quadro RTX 4000 的 Python 3.8 和 CUDA 11.7 说明仅供原交付机参考。

## 按环节操作

首次使用请按 [完整运行说明](运行说明文档.md) 操作。下表是各环节的详细参考，不需要重复执行相同安装步骤。

| 环节 | 说明 | 主要入口 |
|---|---|---|
| 环境安装 | [RTX 5060](运行说明文档.md) / [原 Quadro](docs/环境安装_手动_Python38.md) | 手动命令；setup.py 构建 CRN 扩展 |
| 数据预处理 | [预处理说明](docs/数据预处理_手动.md) | scripts/data/merge_radar_txt.py、scene_preprocess_interface.py |
| 检查（按需） | [检查说明](docs/检查_手动.md) | 环境、投影、dataloader / GPU 前向独立运行 |
| 训练 | [训练说明](docs/训练_手动.md) | exps/det/CRN_scene_dynamic.py |
| 评估 | [评估说明](docs/评估_手动.md) | scripts/evaluation/eval_scene.py |

原 Quadro 可选的 [MMCV 1.6.0 手动编译](docs/MMCV1.6.0_手动编译.md) 不属于每次运行的必经步骤。检查也不是训练的状态门槛；各程序只校验自身需要的输入。

## 场景模板

- configs/scene_template.json：单 case。
- configs/scene_multicase_template.json：按完整 case 分配 train/val/test。
- configs/scene_multicase_within_case_template.json：每 case 内按时间顺序划分训练/测试。

复制模板后填写实际数据路径、标定和训练参数；模板中的 S3 标定值只是示例，不代表新场景实测值。默认不使用 SNR，评估默认不启用跟踪。
