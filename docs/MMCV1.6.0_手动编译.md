# 可选：手动编译 MMCV 1.6.0 CUDA 算子

已有 MMCV 1.6.0 算子可正常运行时，跳过本节。只有需要重新构建时才执行。

基准仍为 Quadro RTX 4000、Python 3.8、Torch 1.11.0、torchvision 0.12.0、NumPy 1.23.5，系统提供 CUDA Toolkit 11.7。不安装系统驱动、不重装 Torch，不调用任何一键安装或旧 cu121 编译脚本。

## 1. 激活环境，进入项目根目录

先激活原先能够运行 CRN 的 Python 环境。下面路径是示例，替换成目标机实际项目根目录：

```bash
cd /home/wy666/CRN_TEST_delivery
```

以下命令在同一个 Bash 终端逐条执行。编译过程不创建新环境；安装步骤会替换当前环境的 mmcv-full，应优先在原环境的克隆副本验证，不直接拿唯一的可用环境试错。

构建工具和普通依赖先按 [环境安装说明](环境安装_手动_Python38.md) 第 2 节准备。保持已有 Torch/torchvision/NumPy，不额外运行 MMCV 源码的未锁版 requirements 或 optional.txt。

## 2. 查看实际 Python 和编译工具

```bash
command -v python nvcc gcc g++ ninja
python -c "import sys, torch, numpy; print(sys.executable); print(sys.version); print('Torch:', torch.__version__, 'Torch CUDA:', torch.version.cuda, 'NumPy:', numpy.__version__)"
nvcc --version
gcc --version
g++ --version
```

沿用原先成功构建扩展的 CUDA/宿主编译器组合，不强制换 GCC 11，也不跳过 PyTorch 的 CUDA/编译器兼容性检查。版本不符、工具缺失或构建器拒绝当前工具链时先停止，请环境维护者提供兼容工具链，不靠重装 Torch 或修改版本检查解决。

当前终端的 CUDA_VISIBLE_DEVICES 保持不变；多卡时由操作者按设备分配选择 GPU，不自动选卡。

## 3. 设置构建变量

nvcc 已能通过上一节找到时，设置 Toolkit 路径：

```bash
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export PATH="$CUDA_HOME/bin:$PATH"
export CC="${CC:-$(command -v gcc)}"
export CXX="${CXX:-$(command -v g++)}"
export TORCH_CUDA_ARCH_LIST=7.5
export MAX_JOBS=2
unset MMCV_CUDA_ARGS
```

若 nvcc 是包装器，CUDA_HOME 应改成管理员提供的实际 Toolkit 根目录。CC/CXX 优先保留当前环境已有设置；没有设置时使用 PATH 中的 gcc/g++。不要沿用旧 cu121 实验中的强制 C++17 或其他兼容补丁。

本源码的 C++ 与 nvcc 编译参数保留原始 C++14，不改 setup.py。

## 4. 解压随项目提供的本地源码

```bash
MMCV_ARCHIVE="$PWD/mmcv_offline/mmcv-full-1.6.0.tar.gz"
tar -tzf "$MMCV_ARCHIVE" >/dev/null
MMCV_BUILD="$(mktemp -d /tmp/crn_mmcv16.XXXXXX)"
tar -xzf "$MMCV_ARCHIVE" -C "$MMCV_BUILD"
MMCV_SRC="$MMCV_BUILD/mmcv-full-1.6.0"
printf '构建目录：%s\n' "$MMCV_BUILD"
```

源码包已随项目提供，这一步不联网下载，也不覆盖项目源码。目录位于临时位置；失败时保留，方便查日志。

## 5. 先编译 wheel，不安装

```bash
set -o pipefail
MMCV_WITH_OPS=1 FORCE_CUDA=1 \
  PYTHONUNBUFFERED=1 \
  NINJA_STATUS='[MMCV %f/%t | %p | 已用 %e s] ' \
  python -m pip wheel -v --no-index --no-deps --no-build-isolation \
  --no-cache-dir -c "$PWD/environment/constraints_py38.txt" \
  --wheel-dir "$MMCV_BUILD/wheels" "$MMCV_SRC" \
  2>&1 | tee "$MMCV_BUILD/mmcv_build.log"
```

- MMCV_WITH_OPS=1：构建带算子的 mmcv-full。
- FORCE_CUDA=1：构建 CUDA 分支，避免误构建成只有 CPU 算子的版本。
- --no-index / --no-deps / --no-build-isolation：本次只使用本地源码和当前环境，不下载其他包、不临时换构建依赖。
- MAX_JOBS=2：限制并行编译任务数量，减少内存压力；内存不足可改为 1 后重新编译。
- -v 与 NINJA_STATUS：显示编译输出及任务计数；显示格式取决于当前 Torch/Ninja。任务达到总数后仍有链接和打包，不等于已安装；不估算剩余分钟数。
- pipefail：编译失败时不让 tee 把失败掩盖成成功。

只有命令成功结束、显示 wheel 构建成功后才能继续。失败时查看日志中第一条编译错误；此时尚未替换环境中的 MMCV。

```bash
ls -lh "$MMCV_BUILD"/wheels/mmcv_full-1.6.0-*.whl
```

## 6. 确认后安装生成的 wheel

只有确实需要替换 MMCV 时才执行；不要先卸载已有可用版本，也不要在失败后继续执行。

```bash
python -m pip install --no-index --no-deps --force-reinstall \
  -c "$PWD/environment/constraints_py38.txt" \
  "$MMCV_BUILD"/wheels/mmcv_full-1.6.0-*.whl
```

这一步只安装本地编译的 MMCV 1.6.0，不下载其他依赖，不升级 Torch、NumPy 等包。它不是完整离线环境安装流程：所需 Python 依赖和系统工具必须已准备好。

不要同时安装 mmcv 和 mmcv-full 两个分发，它们共用 mmcv 模块目录。若已有两者并存，先由环境维护者处理，不能靠覆盖安装保证恢复。

生成的 wheel 只用于匹配的 Python、Torch、CUDA/ABI 和系统环境，不作为跨机器通用二进制包。另一个不兼容环境应从源码重新构建。

## 7. 单独检查 MMCV

先检查版本、扩展导入与配置格式化：

```bash
python - <<'PY'
import mmcv
import mmcv.ops
assert mmcv.__version__ == '1.6.0', mmcv.__version__
assert 'probe' in mmcv.Config(dict(probe=1)).pretty_text
print('MMCV 1.6.0 import / Config: PASS')
PY
```

再执行一个非空输入的真实 CUDA 体素化算子：

```bash
python - <<'PY'
import torch
from mmcv.ops import Voxelization
assert torch.cuda.is_available(), 'No visible CUDA GPU'
points = torch.tensor([[0.25, 0.25, 0.25, 1.0]], device='cuda')
operation = Voxelization(
    voxel_size=[1.0, 1.0, 1.0],
    point_cloud_range=[0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
    max_num_points=4, max_voxels=(8, 8))
voxels, coordinates, counts = operation(points)
torch.cuda.synchronize()
assert voxels.is_cuda
assert coordinates.tolist() == [[0, 0, 0]], coordinates
assert counts.tolist() == [1], counts
print('MMCV CUDA voxelization: PASS | GPU:', torch.cuda.get_device_name(0))
PY
```

这只验证执行的 MMCV 功能，不等于所有 MMCV 算子或 CRN 完整模型通过。随后回到环境安装说明编译 CRN 两个 pooling 扩展；两类算子分开处理。

常见错误：

| 错误 | 处理 |
|---|---|
| 找不到 nvcc、头文件或 CUDA 库 | 使用完整 CUDA Toolkit，检查 CUDA_HOME；只有驱动或单个 nvcc 文件不够 |
| CUDA/编译器版本检查失败 | 使用原先兼容的工具链；不要跳过检查或自动替换 Torch |
| 编译进程被 Killed | 减少 MAX_JOBS，检查主机内存/配额 |
| 缺少构建或运行依赖 | 返回环境安装第 2 节补齐锁定依赖；不要取消 --no-deps 让解析器任意升级 |
| Config.pretty_text 报 YAPF 错误 | 使用新清单中的 yapf 0.40.1 和 importlib-metadata，不安装最新版替代 |
| 安装成功但只有 CPU 算子 | 核对 MMCV_WITH_OPS/FORCE_CUDA、完整编译日志，并执行上面的 CUDA 检查 |

## 来源与验证范围

本地源码来自 [PyPI 的 mmcv-full 1.6.0 发布](https://pypi.org/project/mmcv-full/1.6.0/)，上游编译方法参考 [MMCV 1.6.0 官方文档](https://mmcv.readthedocs.io/en/v1.6.0/get_started/build.html)。交付端已核对源码包 SHA-256、版本和构建文件；尚未在目标 Quadro / Torch 1.11 环境执行本节编译与 GPU 检查。
