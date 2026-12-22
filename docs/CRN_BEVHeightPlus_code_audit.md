# CRN 与 BEVHeight++ 本地代码核查

核查日期：2026-11-27。依据为本地当前工作区源码，包括本地修改和新增文件；张量形状由配置与源码运算推导，未执行 GPU 前向验证。

| 项目 | WSL 路径 |
|---|---|
| CRN | `/home/wy666/CRN_TEST_delivery` |
| BEVHeight++ | `/home/wy666/projects/BEVHeight_Plus` |

下文文件路径分别相对于各项目根目录。

## 1. 主要结论

- CRN 当前通过雷达点投影生成稀疏 `depth_gt`，其内容是 `[u, v, 相机前向深度]`；它与同帧 PV 雷达文件的前三列一致。
- CRN 当前训练入口虽然加载深度标签并返回深度预测，但训练、验证都只计算检测损失，深度损失固定记为 0。深度分支参与提升，可经检测损失获得梯度。
- CRN 雷达先在图像横向—相机深度平面编码为 context 和 occupancy，进入 RVT；图像与雷达特征共用几何坐标池化到 BEV 后，再进入 MFA。
- BEVHeight++ 主网络融合的是图像的 Depth/Height 两个分支，没有雷达点云输入。仓库另外存在关联、KF/EKF 和对象级精修等雷视后处理脚本。

## 2. 张量记号

| 记号 | 含义 |
|---|---|
| `B` | batch size |
| `S` | sweep 数 |
| `N` | 相机数 |
| `P` | 每相机雷达点数上限 |
| `H, W` | 网络输入图像高度、宽度 |
| `h, w` | 图像特征高度、宽度；当前为 `H/16, W/16` |
| `D` | 深度 bin 数 |
| `K` | 高度 bin 数 |
| `C` | 图像 context 通道数；当前配置为 80 |
| `Ny, Nx` | BEV 的 y、x 网格数；空间轴顺序为 `[Ny, Nx]` |
| `Q` | BEV token 数，`Ny × Nx` |
| `BN` | 相机维并入 batch，即 `B × N` |

CRN 当前场景入口为 `S=N=1`。多 sweep 或不同场景的数值尺寸必须按实际配置重新计算。

## 3. CRN 模块位置与输入／输出

| 文件路径 | 核心类／方法 | 输入 → 输出 |
|---|---|---|
| `layers/backbones/base_lss_fpn.py` | `BaseLSSFPN`；`get_cam_feats`、`create_frustum`、标准 LSS 提升 | 图像 `[B,S,N,3,H,W]` → 特征 `[B,S,N,512,h,w]`；标准深度提升为 `[BN,80,D,h,w]`。当前网络实例化其子类 `RVTLSSFPN` |
| `layers/backbones/rvt_lss_fpn.py` | `DepthNet` | 单 sweep 特征 `[BN,512,h,w]` → `[BN,D+80,h,w]`，拆为深度概率 `[BN,D,h,w]` 和 context `[BN,80,h,w]` |
| `layers/backbones/pts_backbone.py` | `PtsBackbone` | 雷达点 `[B,S,N,P,5]` → context `[BN,S,80,D,w]`、occupancy `[BN,S,1,D,w]` |
| `layers/backbones/rvt_lss_fpn.py` | `RVTLSSFPN._forward_single_sweep` | 深度提升 `[BN,80,D,h,w]` → 掩膜并沿 `h` 求和 `[BN,80,D,1,w]`；结合雷达分支，经池化输出单 sweep `[B,160,Ny,Nx]`；完整特征返回 `[B,S,160,Ny,Nx]` |
| `layers/backbones/rvt_lss_fpn.py` | `ViewAggregation` | 两种图像提升结果拼接为 `[BN,160,D,1,w]`；内部重排为 `[BN,160,w,D]` → `[BN,80,w,D]`，恢复为 `[BN,80,D,1,w]` |
| `ops/average_voxel_pooling_v2/average_voxel_pooling.py` | `AverageVoxelPooling` | 坐标 `[B,N,D,1,w,3]`、特征 `[B,N,D,1,w,160]`、位置标记和 `voxel_num[3]` → BEV `[B,160,Ny,Nx]`、计数 `[B,1,Ny,Nx]` |
| `ops/voxel_pooling_v2/voxel_pooling.py` | `VoxelPooling` | 基础 LSS 的坐标 `[B,N,D,h,w,3]`、特征 `[B,N,D,h,w,C]` → `[B,C,Ny,Nx]`；当前 RVT 路径不调用该求和池化 |
| `layers/fuser/multimodal_feature_aggregation.py` | `MFAFuser` | `[B,S,160,Ny,Nx]`，拆为图像／雷达各 80 通道 → 当前单 sweep 输出 `[B,128,Ny,Nx]` |
| `layers/modules/multimodal_deformable_cross_attention.py` | `DeformableCrossAttention` | query `[B,Q,128]`、图像 value `[B,Q,80]`、雷达 value `[B,Q,80]` → `[B,Q,128]` |
| `models/camera_radar_net_det.py` | `CameraRadarNetDet` | 组织 `PtsBackbone → RVTLSSFPN → MFAFuser → BEVDepthHead`；训练时额外返回深度概率 |

### 3.1 标准 LSS 与当前 RVT 的区别

标准 LSS 使用图像 context 与预测深度分布的外积，得到完整视锥特征，再进行几何投影和池化。

当前 RVT 在此基础上执行：

1. 使用投影几何的高度有效性掩膜，对完整视锥特征进行筛选。
2. 沿图像特征高度求和，得到 `[BN,80,D,1,w]`。
3. 利用雷达 occupancy 构造另一份雷达引导的图像提升特征。
4. 将两份图像特征拼接，经 `ViewAggregation` 压回 80 通道。
5. 与 80 通道雷达 context 拼接，在同一几何网格上进行平均体素池化。

`get_geometry_collapsed` 返回的几何坐标为 `[B,N,D,1,w,3]`，有效性掩膜为 `[B,N,D,h,w]`。池化前将几何坐标的 z 索引设为 0，以压缩 z 轴。

当前 RVT 实际调用 `AverageVoxelPooling`，其前向将同一 BEV 格子的累加特征除以计数；基础 LSS 的 `VoxelPooling` 则执行求和。

### 3.2 本地 test1 配置的具体尺寸

依据 `configs/test1.json`：图像为 `512×1408`，深度范围为 `[2,242)`、步长 2，故 `D=120`；BEV x 范围 `[0,192]`、y 范围 `[-40,40]`，网格为 `0.4×0.4 m`，故 `Ny=200, Nx=480`。

```text
图像输入             [B,1,1,3,512,1408]
图像特征             [B,512,32,88]
DepthNet 输出        [B,200,32,88]
深度概率             [B,120,32,88]
图像 context         [B,80,32,88]
原始深度提升         [B,80,120,32,88]
高度压缩后           [B,80,120,1,88]

雷达输入             [B,1,1,1536,5]
Pillar Scatter       [B,64,240,176]
雷达 FPN 特征        [B,384,120,88]
雷达 context         [B,1,80,120,88]
雷达 occupancy       [B,1,1,120,88]

RVT 拼接池化前特征   [B,1,120,1,88,160]
RVT 完整 BEV 输出    [B,1,160,200,480]
MFA 输出             [B,128,200,480]
```

场景尺寸由 `exps/det/CRN_scene_dynamic.py` 中的 `CRNDynamicScene` 覆盖，推导规则在 `config/scene_config.py` 的 `derived` 属性中。`config/model_config.py` 的基础尺寸不代表所有场景的实际输入／输出。

## 4. CRN 的稀疏深度真值构造与实际训练用途

### 4.1 预处理生成

核心文件为 `scripts/data/scene_preprocess_interface.py`，关键函数为 `radar_point_to_bev`、`normalized_world_to_standard_camera` 和 `_prepare_single`。

流程如下：

1. 读取雷达 CSV。支持极坐标距离／方位角，以及雷达局部 Cartesian x/y 两种输入。
2. 若输入是斜距，利用雷达与假定回波平面的高度差，将其转换为水平距离：

   ```text
   Δheight = radar_height − return_height
   r_horizontal = sqrt(r_slant² − Δheight²)
   ```

3. 应用方位角方向约定、雷达 yaw 和世界平面位置，得到归一化世界坐标。点的 z 取配置的 `return_height_above_ground_m`。
4. 世界坐标经外参转到标准相机坐标 `(right, down, forward)`。世界地面高度归一化和相机坐标轴约定也在该变换中处理。
5. 用相机内参投影：

   ```text
   u = cx + fx × right / forward
   v = cy + fy × down / forward
   ```

6. 对 `forward > 0.1` 且投影位于原图内的点，分别写入 float32 二进制文件：

   | 文件 | 每行字段 |
   |---|---|
   | `radar_pv_filter/<key>.png.bin` | `[u,v,forward,signal,vx_radial,vy_radial,sweep_id]` |
   | `depth_gt/<key>.png.bin` | `[u,v,forward]` |

因此，这里的 `depth_gt` 是根据雷达回波平面假设、标定和投影构造的稀疏相机深度，不是从仿真深度相机或 LiDAR 读取的稠密真值，也不是用 3D 检测框填充的深度。

本地样本核对：`test1_5060_case1_000300.png.bin` 的 PV 雷达与深度文件均含 15 行，深度文件逐项等于 PV 雷达文件的前三列。

### 4.2 数据加载

核心文件为 `datasets/nusc_det_dataset.py`，类为 `NuscDatasetRadarDet`，方法为 `depth_transform`。

- 读取 `depth_gt` 为 `[M,3]`，字段为 `[u,v,forward]`。
- 对像素坐标执行与图像对应的缩放、裁剪、翻转和旋转。
- 将深度值写入零初始化的 `[H,W]` 图；无点位置保持 0。
- 同一像素有多个点时使用赋值覆盖；该函数没有实现最近深度筛选。
- collate 后得到 `[B,S,N,H,W]`。

### 4.3 当前没有显式深度监督损失

`exps/scene_model.py` 的 `SceneLightningModel.training_step`：

- 从 batch 中取出图像、标定、3D 检测标签和 PV 雷达点，忽略深度标签。
- 调用模型并获取检测预测与深度预测，但忽略深度预测。
- 只计算并返回检测损失，将 `train/depth` 记录为零。

`validation_step` 同样返回零深度损失。因此，“生成并加载 depth_gt”与“使用 depth_gt 进行深度监督”在当前代码中是两件事；后者没有启用。

## 5. CRN 雷达编码与 RVT／MFA 输入链路

### 5.1 PV 雷达点字段

`datasets/nusc_det_dataset.py` 的 `transform_radar_pv` 将磁盘七列数据转换为模型五列输入：

```text
磁盘： [u, v, camera_depth, signal, vx_radial, vy_radial, sweep_id]
模型： [u_aug, camera_depth, 1, signal_normalized, speed_normalized]
```

具体处理：

- 像素坐标进行图像增强变换及视野过滤。
- 当前入口设置 `remove_z_axis=True`，图像纵坐标在过滤后置为常数 1，再将坐标顺序从 `[u,v,d]` 调整为 `[u,d,v]`。
- 信号特征按场景选择 SNR、RCS 或禁用，执行 `(signal−mean)/std`。`test1.json` 设置 `type=none`，预处理固定写 0，归一化参数为 mean=0、std=1。
- 速度特征为 `(sqrt(vx_radial²+vy_radial²)−0.677)/1.976`。这里的 vx/vy 由径向速度沿雷达方向分解，不是目标真实平面速度；取模后不保留径向速度符号。
- 当前训练随机丢弃 10% 雷达点；超过 P 时采样，不足时用 -999 填充，空点集有兜底点。默认 `P=1536`。

代码还支持可选可靠度 q：七列文件增加为八列、模型输入增加为六列。当前标准场景入口使用七列文件和五维输入，没有默认启用该分支。

### 5.2 雷达特征编码

`layers/backbones/pts_backbone.py` 的 `PtsBackbone`：

```text
[u, depth, 1] PV 体素化
→ PillarFeatureNet（输入5维，特征32/64维）
→ PointPillarsScatter
→ SECOND
→ SECONDFPN
→ pred_context：80通道
→ pred_occupancy：1通道，sigmoid
```

体素化坐标是图像横向—相机深度平面，尚未处于世界 BEV 平面。场景派生配置为：

```text
PV voxel size = [8像素, 深度bin步长/2, 2]
PV Scatter 网格 = [2D, W/8]
FPN 输出空间尺寸 = [D, W/16]
```

### 5.3 进入 RVT

`layers/backbones/rvt_lss_fpn.py` 中：

1. `DepthNet` 预测图像 context 与深度分布，形成图像深度提升特征。
2. 深度提升经高度有效性掩膜并沿图像高度求和，形成 `[BN,80,D,1,w]`。
3. 雷达 occupancy 与沿图像高度压缩的 context 相乘，也形成 `[BN,80,D,1,w]`。
4. 两者拼接成 160 通道，经 `ViewAggregation` 得到 80 通道图像特征。
5. 将该图像特征与 80 通道雷达 context 拼接，形成 `[B,N,D,1,w,160]`，共用几何坐标进行平均体素池化。

### 5.4 进入 MFA

`layers/fuser/multimodal_feature_aggregation.py` 的 `MFAFuser`：

1. 从 RVT 输出的 160 通道 BEV 中拆出图像／雷达各 80 通道。
2. 各自 LayerNorm、展平为 `[B,Q,80]`。
3. 拼接并线性投影，得到 `[B,Q,128]` query。
4. 执行 6 层可变形交叉注意力与 FFN；配置为 4 heads、每模态 4 个采样点。
5. 恢复为 `[B,128,Ny,Nx]`，送入检测头。

网络入口见 `models/camera_radar_net_det.py` 的 `CameraRadarNetDet.forward`。

## 6. BEVHeight++ 模块位置与输入／输出

| 文件路径 | 核心类／方法 | 输入 → 输出 |
|---|---|---|
| `layers/backbones/lss_fpn.py` | `HeightNet` | 图像特征 `[BN,512,h,w]` 加相机参数；`model_type=2` 时输出 `[BN,D+K+C,h,w]`，拆成 depth、height 概率和 context |
| `layers/backbones/lss_fpn.py` | `LSSFPN._process_depth_features`、`depth2location` | depth `[BN,D,h,w]` 与特征 `[BN,C+K,h,w]` → `[BN,C+K,D,h,w]`；反投影坐标 `[B,N,D,h,w,3]`；池化为 `[B,C+K,Ny,Nx]` |
| `layers/backbones/lss_fpn.py` | `LSSFPN._process_height_features`、`height2localtion` | height `[BN,K,h,w]` 与特征 `[BN,C+K,h,w]` → `[BN,C+K,K,h,w]`；高度投影坐标 `[B,N,K,h,w,3]`；池化为 `[B,C+K,Ny,Nx]` |
| `ops/voxel_pooling/voxel_pooling.py` | `VoxelPooling` | 坐标 `[B,N,L,h,w,3]`、特征 `[B,N,L,h,w,C′]`，其中 `L=D` 或 `K` → 求和池化输出 `[B,C′,Ny,Nx]` |
| `layers/backbones/dh_fusion.py` | `DHFusion`、`DHFusionLayer`、`DeformAttention` | depth BEV 与 height BEV 各 `[B,C+K,Ny,Nx]` → 内部 `[B,Q,C+K]` → `[B,C+K,Ny,Nx]` |
| `models/bev_height_plus.py` | `BEVHeightPlus` | 图像 `[B,S,N,3,H,W]` 与标定 → `LSSFPN` → `BEVHeightHead`；无雷达输入参数 |

`model_type` 的含义为 0＝BEVDepth、1＝BEVHeight、2＝BEVHeight++。上述双分支形状对应 `model_type=2`。

### 6.1 Height／Depth 提升的实现细节

- Depth 分支：使用图像射线与深度 bin，经内参逆变换、相机到 ego 变换及 BEV 增强计算坐标。
- Height 分支：使用高度 bin、`sensor2virtual_mats`、`reference_heights` 和标定，求图像射线在指定高度上的位置，再转换到 ego／BEV。
- 双分支模式先将 C 维 context 与 K 维 height 概率拼接，再分别进行两种提升。因此当前 `C=K=80` 时，池化特征通道为 160，不是 80。
- `DHFusion` 使用 depth BEV 作为 query、height BEV 作为 key/value，执行 3 层、8 heads 的融合；这些输入均来自图像。

### 6.2 本地 S3／S2 配置实例

| 配置文件 | 图像／特征尺寸 | D / K | HeightNet 输出 | 两分支及 DHFusion 输出 |
|---|---|---|---|---|
| `exps/s3/bev_height_plus_s3_r50_576_1024.py` | `576×1024`／`36×64` | `169 / 80` | `[BN,329,36,64]` | `[B,160,160,256]` |
| `exps/s2/bev_height_plus_s2_r50_576_1024.py` | `576×1024`／`36×64` | `249 / 80` | `[BN,409,36,64]` | `[B,160,64,480]` |

以 S3 为例，Depth 提升张量为 `[BN,160,169,36,64]`，Height 提升张量为 `[BN,160,80,36,64]`。

## 7. BEVHeight++ 仓库中的雷视后处理

以下模块独立于主检测网络，处理已生成的视觉检测结果和雷达量测。它们不是 CRN 的 RVT/MFA，也不是 BEVHeight++ 的 DHFusion。

| 文件路径 | 核心类／函数 | 输入 → 输出 |
|---|---|---|
| `scripts/localization_v2/data.py` | 无专用类；`load_frames`、`assign_radar` | 视觉中心 NumPy `[M,2]`、雷达 NumPy `[R,4]`，字段 `[Range,Angle,Speed,SNR]` → 一对一关联字典 |
| `scripts/localization_v2/tracking.py` | 无专用类；`run`、`radar_updates`、`update` | 视觉中心 `[M,2]` 与雷达 `[R,4]` → KF/EKF 后的中心 `[M,2]`；轨迹状态 `[4]`、协方差 `[4,4]` |
| `scripts/localization_v2/instance_refine.py` | `build_features`、`fit_head`；网络为 `nn.Sequential` | 几何／雷达／历史特征 `[M,15]`；可拼接 ROI 的 PCA16 特征形成 `[M,31]` → 径向修正 `[M,1]` → 修正中心 `[M,2]` |
| `scripts/localization_v2/s2_postprocess.py` | `load_frames` | S2 七列 BEV 雷达记录 → 四列距离／角度／速度／信号量测，接入上述后处理 |

其中 `tracking.py` 可执行距离更新和可选径向速度更新；`instance_refine.py` 使用冻结的 ResNet50 提取 ROI 特征，2048 维特征经训练集 PCA 降至 16 维，再与几何特征拼接训练小型径向修正头。

## 8. 阅读源码入口

- CRN 网络组织：[CameraRadarNetDet](../models/camera_radar_net_det.py)。
- CRN 训练损失：[SceneLightningModel](../exps/scene_model.py)。
- CRN 投影数据生成：[scene_preprocess_interface.py](../scripts/data/scene_preprocess_interface.py)。
- CRN 点与深度加载：[nusc_det_dataset.py](../datasets/nusc_det_dataset.py)。
- CRN 场景示例：[test1.json](../configs/test1.json)。
- BEVHeight++ 主干：`/home/wy666/projects/BEVHeight_Plus/layers/backbones/lss_fpn.py`。
- BEVHeight++ 双分支融合：`/home/wy666/projects/BEVHeight_Plus/layers/backbones/dh_fusion.py`。
- BEVHeight++ 雷视后处理：`/home/wy666/projects/BEVHeight_Plus/scripts/localization_v2/`。
