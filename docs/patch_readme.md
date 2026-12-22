# 甲方实测数据坐标系适配与下午调试指南

> 本文档用于在**不修改 CRN 原有核心代码、不修改原始雷达 CSV / 原始图片 / 原始逐帧 JSON、不生成每帧中间 JSON 文件**的前提下，将甲方实测数据（`+X 横向向右, +Y 纵向向前, +Z 向上`）接入 CRN 训练与评估流程。

---

## 一、核心问题梳理：为什么模板直接跑会投影错位 / 报错？

项目模板（`configs/scene_multicase_template.json`）默认针对仿真数据（如 `300.json`），与甲方实测数据在 4 个关键约定上存在冲突：

| 项目                       | 模板 / CRN 默认约定                            | 甲方真实数据实际情况                                                     | 不处理导致的后果                                                                  |
| -------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------- |
| **相机外参输出轴向** | `camera_forward_left_up`（`[前, 左, 上]`） | 标准针孔相机 **`[右, 下, 前]`**（`camera_right_down_forward`） | 代码额外左乘轴交换矩阵，导致深度变负或位置全飞，**红框画不出来**            |
| **世界地面高度**     | `ground_z_world_m: -30.0`                    | 原点在脚下地面，路面 **`z = 0.0`**                               | 所有目标被强行压到地下 30 米再投影，**框整体偏下掉出画面**                  |
| **世界水平坐标轴**   | **`+X 向前, +Y 向左`**                 | **`+X 向右, +Y 向前`**（相差 90°）                              | 雷达方向错 90°；进 `prepare` 后 BEV 范围越界、检测头距离加权和评估纵横误差全反 |
| **图幅与雷达输入**   | 4K `3840×2160`、`without_xy` 极坐标       | 如 `2304×1296`、`with_xy`（CSV 已对齐世界系）                       | 图幅/缩放 `resize_lim` 校验报错、雷达列名读错                                   |

### 解决方案原理（极简架构）

1. **配置文件只维护 1 份 `configs/scene.json`**：把外参矩阵前两列换位并取负（转成 CRN 坐标）、把雷达 `with_xy` 列映射对调并设为 `right`（不改 CSV 原文件）。
2. **用 `scripts/data/patch.py` 作为内存转接接口**：在运行 `preview` 和 `prepare` 时，在 Python 内存里自动把甲方逐帧标注 JSON 从 `(X右, Y前)` 转成 `(X前, Y左)`，转完直接交给 CRN 原生逻辑处理，**硬盘上零中间 JSON 产物**。
3. **训练与评估完全走原生命令**：使用同一份 `configs/scene.json` 直接跑 `CRN_scene_dynamic.py` 和 `eval_scene.py`。

---

## 二、下午实操 5 步走（按顺序执行，不要跳步）

> ⚠️ **防踩坑提醒**：如果配置里还留着旧的未转换外参或旧的雷达配置，才需要按下面第 1 步改；**不要把外参或雷达映射自己改过一次又再手动改一次（换两次列会变成 180°）！**

### 第 1 步：准备并检查唯一的配置文件 `configs/scene.json`

从 `configs/scene_multicase_template.json` 复制一份为 `configs/scene.json`，逐项确认下面 4 个区块（原始 `radar_csv`、`image_dir`、`annotation_dir` 路径直接填甲方原目录）：

#### 1.1 `inputs` 区块（不改 CSV，靠映射完成 90° 转换）

```json
"inputs": {
  "radar_coordinate_mode": "with_xy",
  "radar_xy_y_positive": "right",
  "image_filename_template": "{frame:06d}.png",
  "annotation_filename_template": "{frame:06d}.json",
  "frame_id_offset": 0,
  "radar_columns": {
    "frame": "Frame",
    "x": "Y",
    "y": "X",
    "radial_speed": "Speed"
  },
  "cases": [ ... ]
}
```

- **核对要点**：
  - `"x"` 填 CSV 中**纵向向前**那一列的真实表头（默认 `"Y"`），`"y"` 填 CSV 中**横向向右**那一列的真实表头（默认 `"X"`）；
  - `"radar_xy_y_positive"` **必须设为 `"right"`**（代码会把映射到 `y` 的原 `X` 列自动取反，变成 CRN 的向左 `+Y`）；
  - 文件名若是 `000122.png` 用 `"{frame:06d}.png"`，若是 `122.png` 用 `"{frame}.png"`；
  - `frame_id_offset = 相机/JSON帧号 - 雷达CSV帧号`。

#### 1.2 `calibration` 区块（改约定、地面高度、真实图幅内参、旋转后新外参）

- `"coordinate_convention"`: 必须改为 **`"world_forward_left_up__camera_right_down_forward"`**
- `"ground_z_world_m"`: **`0.0`**
- `"camera"`:
  - `intrinsics`、`image_width`、`image_height` 填入真实标定参数与原图像素宽高；
  - `world_to_camera_4x4`：**把甲方原 4×4 外参矩阵每一行 `[a, b, c, d]` 改为 `[b, -a, c, d]`**（第 3、4 列不动）。
  - *（对照参考：若使用你截图中的 `2304×1296` 相机参数，转换后直接粘贴下面 4 行即可）*：
    ```json
    "world_to_camera_4x4": [
      [-0.15797992854813453, -0.9872695256424591,  -0.01847236967253424, 0.27958379274001777],
      [-0.08821663429550414,  0.032743707463024685, -0.9955629940165258, 20.138127831903965],
      [ 0.9834938587185882,  -0.15564939241542036, -0.09226644299815666, 4.742857904895167],
      [ 0.0,                  0.0,                  0.0,                 1.0]
    ]
    ```
- `"radar"`:
  - `"position_world_xy_m": [0.0, 0.0]`
  - `"yaw_deg": 0.0`
  - `"return_height_above_ground_m": 0.0`
  - `"signal_feature": { "type": "none", "normalization": "none" }`（默认不用 SNR 时保持 `"none"`）

#### 1.3 `model` 区块

- **删掉 `model.image_augmentation.resize_lim` 这一行**（让程序根据原图宽高和 `[512, 1408]` 自动计算最小缩放），或者按 `>= max(512/H, 1408/W)` 手动填写（例如 `2304×1296` 需填 `[0.62, 0.64]`，模板的 `[0.37, 0.38]` 会报错）。

#### 1.4 `bev` / `dataset_split` / `training` / `output`

- `bev` 保持 CRN 前向范围（如 `x_bound_m: [0.0, 192.0]`, `y_bound_m: [-40.0, 40.0]`，网格数须被 `8` 整除）；
- 如果使用 `within_case_chronological` 切分，必须设 `"training.validate_during_training": false`；
- `output.data_root` 和 `output.output_root` 建议使用新路径（不与旧实验目录混用）。

---

### 第 2 步：静态检查配置与路径（不读坐标、不写文件）

```bash
cd /home/wy666/CRN_TEST_delivery
conda activate <你的CRN环境名>

python scripts/check_scene_interface.py --config configs/scene.json
```

- **通过标志**：末尾打印 `[PASS] Raw-data/configuration checks complete`。

---

### 第 3 步：运行 `patch.py preview` 看投影对齐（最关键的验收关卡）

> ⚠️ **必须通过 `patch.py preview` 运行，不要直接跑原生 `preview_scene_projection.py`**。

```bash
# 多 case 时指定 --case-id；单 case 配置去掉 --case-id case1
python scripts/data/patch.py preview \
  --config configs/scene.json \
  --rotation-mode x_ccw \
  --case-id case1 \
  --max-frames 5
```

如果想看特定帧（例如第 122 帧），把 `--max-frames 5` 换成 `--frames 122`。

- **怎么看结果**：
  1. **看终端打印的诊断信息**：
     - `CRN GT range`：`X(forward)` 应该是正的前向距离（如 `20 ~ 150 m`），`Y(left)` 应该在车道左右范围内（如 `-30 ~ 30 m`）；
     - `velocity-vs-yaw check`（若 JSON 有 `velocity`）：`within_25deg` 应接近 `100%`（若低于 50% 说明 `--rotation-mode` 选错了）。
  2. **看生成的预览图片**（路径在终端 `[DONE] projection previews: ...` 打印，默认在 `output.output_root/preprocess_preview/<case_id>/`）：
     - **GT 红框**：先确认红框压在画面车辆上，且框的长边顺着车身/车道方向（没有横过来 90°）；
     - **雷达黄点**：再确认黄点落在车辆轮廓/地面底边位置。
  3. **若红框位置对但方向不对**：切换 `--rotation-mode` 重跑 `preview`：
     - `y_ccw`：原 JSON 的 `rotation=0` 朝 `+Y`（纵向向前），逆时针为正
     - `y_cw`：原 JSON 的 `rotation=0` 朝 `+Y`（纵向向前），顺时针为正
     - `x_ccw`：原 JSON 的 `rotation=0` 朝 `+X`（横向向右），逆时针为正

---

### 第 4 步：运行 `patch.py prepare` 生成训练与评估数据

确认第 3 步预览图里**红框和黄点全部对齐**后，用刚才确定好的 `--rotation-mode` 正式生成 `.pkl` 和 `.bin`：

```bash
# 可先加 --dry-run --max-frames 2 试跑检查，确认无误再去掉这两个参数正式生成
python scripts/data/patch.py prepare \
  --config configs/scene.json \
  --rotation-mode <第3步确认的模式，如 y_ccw>
```

生成完成后，按需检查产物与 GPU 前向通路：

```bash
python scripts/check_scene_interface.py --config configs/scene.json --prepared
python scripts/check_installation.py
python scripts/smoke/smoke_scene.py --config configs/scene.json --forward
```

---

### 第 5 步：原生训练与评估（直接使用同一份 `configs/scene.json`）

```bash
# 1. 训练
python -u exps/det/CRN_scene_dynamic.py --config configs/scene.json

# 2. 评估（输出 metrics.json、detections.csv 与 visualizations 叠加图）
python scripts/evaluation/eval_scene.py \
  --config configs/scene.json \
  --ckpt <outputs下的checkpoint>.ckpt \
  --split test
```

*(说明：`eval_scene.py` 导出的 `detections.csv` 中 `x, y, yaw_raw` 为 CRN 标准系 `X前, Y左` 下的坐标。)*

---

## 三、下午调试排障速查表（遇到问题怎么改、改哪里）

> 排查原则：**先调通红框，再调黄点；90% 问题只改命令行参数或 `configs/scene.json`，不碰源码。**

### A. 命令行直接报错退出（未出图 / 未生成数据）

| 报错关键词                                                               | 原因                                                                                                                 | 解决方法（改哪里）                                                                                                                                                    |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `actual image is WxH, config declares ...`                             | 图像实际分辨率与配置不符                                                                                             | 修改 `scene.json` 的 `calibration.camera.image_width / image_height`                                                                                              |
| `minimum image resize is too small to cover model.input_size_hw`       | `resize_lim` 还留着模板 4K 的 `[0.37, 0.38]`                                                                     | 直接删除 `scene.json` 中的 `model.image_augmentation.resize_lim`                                                                                                  |
| `annotation intrinsics/extrinsics differ from the static scene config` | ① 没用 `patch.py` 而直接跑了原生脚本；② `scene.json` 的外参没换列或换了两次列；③ 帧 JSON 内外参自身各帧不一致 | ① 确认命令是 `python scripts/data/patch.py ...`；② 检查 `scene.json` 外参只按 `[b, -a, c, d]` 换过一次；③ 若帧 JSON 外参有微差想跳过校验，见下面 C 节第 2 条 |
| `GT outside configured BEV bounds`                                     | 目标超出了 `bev` 边界                                                                                              | 放宽 `scene.json` 的 `bev.x_bound_m` / `y_bound_m`（注意网格数被 `8` 整除）                                                                                   |
| `model.depth_bound_m ends at ..., but a BEV corner reaches ...`        | BEV 角点投到相机深度超过了 `d_bound[1]`                                                                            | 调大 `scene.json` 的 `model.depth_bound_m[1]`（bin 数被 `4` 整除）                                                                                              |
| `Cannot map required radar CSV columns`                                | `radar_columns` 与 CSV 表头不匹配                                                                                  | 对照 CSV 第 1 行表头修改 `inputs.radar_columns`（注意 `x` 填 Y 表头，`y` 填 X 表头）                                                                            |
| `没有 JSON/图片配对帧`                                                 | 路径错或文件名零填充不对                                                                                             | 检查 `image_dir / annotation_dir` 与 `{frame:06d}` / `{frame}` 模板                                                                                             |
| `Prepared index/manifest already exists`                               | 目标 `output.data_root` 已有旧产物                                                                                 | 在 `scene.json` 更换新的 `output.data_root` 后重跑 `patch.py prepare`                                                                                           |

### B. 投影预览图（`patch.py preview`）异常现象

| 图上看到的现象                                                | 原因                                                                                                                                         | 解决方法（改哪里）                                                                                                                   |
| ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| **完全没有红框**（日志显示 `GT > 0`）                 | `coordinate_convention` 仍写成了 `camera_forward_left_up`；或外参是 `cam->world` 反向矩阵                                              | 确认 `scene.json` 为 `world_forward_left_up__camera_right_down_forward`；若仍无框，检查外参是否求逆了                            |
| **红框整体偏高或严重偏低（沉到地下）**                  | `ground_z_world_m` 不对                                                                                                                    | 确认脚下地面为原点应为 `0.0`（若原点在杆顶 H 米则填 `-H`）                                                                       |
| **红框压在车上，但横过来 90° 或斜角歪成八字**          | `--rotation-mode` 选错                                                                                                                     | 只改命令参数 `--rotation-mode`，在 `y_ccw` / `y_cw` / `x_ccw` 之间切换再看预览                                               |
| **红框对了，但图上完全没有黄点（`visible radar=0`）** | ① `frame_id_offset` 不对；② 雷达原点与外参原点不在同一处（如差了上百米）；③ `radar_xy_y_positive` 设成了 `"left"`（把前向取成负值） | ① 核对 `inputs.frame_id_offset`；② 确保 `"radar_xy_y_positive": "right"`；③ 若原点不重合，命令加 `--origin-xy-offset X0 Y0` |
| **黄点左右镜像**（车在左道，点在右道对称位置）          | 原 CSV 的横向轴与设想相反（向左为正而非向右为正）                                                                                            | 把 `scene.json` 的 `inputs.radar_xy_y_positive` 从 `"right"` 改成 `"left"`                                                   |
| **黄点与车差一个固定水平偏角**（如整体偏了 13°）       | 原 CSV 实际上未和世界轴完全对齐                                                                                                              | 微调 `scene.json` 的 `calibration.radar.yaw_deg`（逆时针为正，单位度）                                                           |
| **黄点整体比车底偏高或偏低半米**                        | 雷达回波假设平面高度差异                                                                                                                     | 微调 `scene.json` 的 `calibration.radar.return_height_above_ground_m`（如 `0.5`）                                              |
| **静止车对，运动车黄点滞后/超前红框**                   | 传感器时间差了 1~2 帧                                                                                                                        | 调整 `scene.json` 的 `inputs.frame_id_offset`                                                                                    |

### C. 少数极端情况需要改代码时，**只改 `scripts/data/patch.py` 这 1 个文件**

1. **每帧标注 JSON 字段名不是 `objects / translation / rotation / velocity`**：
   $\rightarrow$ 修改 `scripts/data/patch.py` 中的 `transform_annotation_inplace`（约第 85~114 行）做字段映射。
2. **每帧 JSON 里的 `extrinsics_matrix_4x4` 各帧有微小数差导致校验报错，确定只以 `scene.json` 为准**：
   $\rightarrow$ 在 `transform_annotation_inplace` 第 92~94 行把转换改为 `annotation.pop('extrinsics_matrix_4x4', None)`。
3. **甲方世界系相对道路斜了一个非 90° 的任意角度（例如歪了 35°，导致车辆跑出 `bev` 边界）**：
   $\rightarrow$ 修改 `scripts/data/patch.py` 的 `convert_xy_to_crn` 和 `convert_extrinsics_4x4` 中的旋转角度，并在 `scene.json` 的 `calibration.radar.yaw_deg` 同步加上该偏转角（仍无需改 CSV）。

---

## 四、文件交付清单（发给现场同事哪个文件、放哪里）

| 文件                          | 是否必须发              | 放到对方项目中的路径                        | 说明                                                                                                                                              |
| ----------------------------- | ----------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`patch.py`**        | **必须发送**      | `CRN_TEST_delivery/scripts/data/patch.py` | 核心转接接口脚本                                                                                                                                  |
| **`patch_readme.md`** | **建议一起发**    | `CRN_TEST_delivery/docs/patch_readme.md`  | 本文档，供现场对照修改 `scene.json` 与排查                                                                                                      |
| **`test_patch.py`**   | 可选发送                | `CRN_TEST_delivery/tests/test_patch.py`   | 单元测试，对方可跑 `python -m unittest discover -s tests -p 'test_patch.py' -v` 验证                                                            |
| 原有核心代码与配置            | **不用发/不用改** | —                                          | `scene_config.py`、`scene_preprocess_interface.py`、`preview_scene_projection.py`、`CRN_scene_dynamic.py`、`eval_scene.py` 等均保持原样 |
