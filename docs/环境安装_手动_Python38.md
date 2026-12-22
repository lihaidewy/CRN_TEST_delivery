# 环境安装：复用目标机 Python 3.8 环境

本文只说明环境阶段；数据预处理、检查、训练、评估均使用各自独立入口。不要用本文执行旧的一键安装器。

## 1. 先检查并复用目标机现有环境

Quadro RTX 4000、Python 3.8、CUDA Toolkit 11.7、Torch 1.11.0、torchvision 0.12.0、mmcv-full 1.6.0、NumPy 1.23.5 是已测试的参考组合，不是要求目标机必须逐项完全相同。若目标机已有其他版本，先检查 CRN 实际使用的功能；通过就复用，不为对齐版本而重装、降级或重编译。MMCV 算子可用时直接复用。

先进入项目根目录，并激活原先能够运行 CRN 的环境。Conda 示例（替换实际环境名称）：

```bash
conda activate 原有环境名称
```

不创建一个空环境后假定原来的算子也在其中。若要隔离测试，可以自行克隆原 Conda 环境；不覆盖原环境。

以下命令中的 python 均指已激活环境的解释器，安装统一使用 python -m pip。本文不安装系统驱动、CUDA Toolkit 或编译器。

## 2. 只处理检查确认缺失或不可用的依赖

先保存安装前的包清单（用于记录，不等于完整环境备份）：

```bash
python -m pip freeze > "environment_before_$(date +%Y%m%d_%H%M%S).txt"
```

先运行项目环境检查：

```bash
python scripts/check_installation.py
```

检查通过时无需安装依赖。若提示模块缺失或某项功能测试失败，再单独安装/调整对应依赖；`environment/requirements_py38.txt` 中的版本仅作参考起点，不代表必须替换现有版本。根目录 `requirements.txt` 仅作说明索引，不是安装命令。

`environment/constraints_py38.txt` 仅用于有意重建干净参考环境，不作为现有环境的版本门槛。检查器会报告已安装的 OpenCV 分发包；多个分发包本身只提示、不直接失败，以 `cv2` 导入和项目图像操作是否成功为准。无桌面服务器若缺 `libGL.so.1`，由管理员安装系统库（Ubuntu/Debian 通常为 `libgl1`）。

## 3. 使用项目内第三方源码

在项目根目录执行：

```bash
export PYTHONPATH="$PWD:$PWD/third_party/mmdetection3d${PYTHONPATH:+:$PYTHONPATH}"
```

优先使用交付的 mmdet3d 源码，不通过 pip 安装第三方目录。其历史 runtime 清单含过时或不适合本环境的约束；不要运行 pip install -e third_party/mmdetection3d。

### 可选：重新编译 MMCV 1.6.0

已有 MMCV 算子能正常运行时跳过。需要重建时，使用随项目提供的 `mmcv_offline/mmcv-full-1.6.0.tar.gz`，按 [MMCV 1.6.0 手动编译](MMCV1.6.0_手动编译.md) 逐条执行。

该说明先在临时目录编译 wheel，成功后再由操作者手动安装；构建失败不会先卸载已有 MMCV。保留原源码 C++14，不调用旧 `build_mmcv_cu121.sh`，不改装 Torch、CUDA 或 NumPy。MMCV 算子与下一节的 CRN pooling 算子仍分开编译。

## 4. 编译 CRN 自定义算子

这与 MMCV 编译是两件事。若当前项目目录已经具有与本环境匹配的两个 CRN 扩展，可以复用；新复制的源码目录通常需要本地编译一次。

使用目标机原先成功编译的 CUDA/编译器环境，不沿用旧 cu121 安装器的 GCC11/C++17 强制参数。若 nvcc 已在 PATH，设置：

```bash
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export TORCH_CUDA_ARCH_LIST=7.5
export MAX_JOBS=2
python setup.py build_ext --inplace
```

前提是 nvcc 能找到；CUDA_HOME 使用特殊包装器或非标准安装路径时改为管理员提供的 Toolkit 根目录。若 PyTorch 的扩展构建报告 CUDA 版本不匹配，应停止本次编译，复用原编译工具链或请环境维护者处理，不重装 Torch 或修改版本检查。此处不要求再次提供核心版本信息。

编译结果应位于 ops/average_voxel_pooling_v2/ 和 ops/voxel_pooling_v2/ 中，分别对应 average_voxel_pooling_ext 和 voxel_pooling_ext。

## 5. 本环节结束

安装不自动进入数据准备或训练。需要时可单独执行导入检查：

```bash
python -c "import torch, torchvision, numpy, mmcv, mmcv.ops; print(torch.__version__, torchvision.__version__, numpy.__version__, mmcv.__version__)"
python -c "from ops.average_voxel_pooling_v2 import average_voxel_pooling_ext; from ops.voxel_pooling_v2 import voxel_pooling_ext; print('CRN ops import: PASS')"
```

导入通过不等于 GPU 完整前向或训练通过。独立检查入口已在第五步整理，详见同目录《检查_手动.md》；检查按需执行，不是训练的强制门槛。

已有依赖解析和相关 CPU 回归验证；新增 MMCV 源码包已核对来源、完整性及版本，尚未在目标机实际重编译，不宣称完成目标机 GPU 验收。
