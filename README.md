# Radar-Camera Fusion Calibration System
# 雷达-相机融合标定可视化系统

> Author: **caiusy**

A modular Python/OpenCV toolkit with a lightweight local web workbench for radar-camera calibration, BEV visualization,
trajectory analysis, vision detection fusion, radar-vision association, evaluation metrics,
and effective detection area analysis.

### 预览 / Preview

| 点对标定 + BEV | 轨迹回放 |
|:---:|:---:|
| ![browser workbench](assets/web_workbench.png) | ![playback](assets/playback_preview.png) |

左图使用仓库生成的模拟数据，右图为轨迹回放示意。二者都不是 ES-MEOT 实测验证结果。

### 轻量 Web 工作台

标定仓库已移除 PyQt6。`server.py` 使用 Python 标准库提供本地 JSON API，
`web/index.html` 是零构建依赖的浏览器界面；原有 `calibration/`、`association/`、
`evaluation/` 和 `range_estimation/` 算法层继续复用。当前帧在服务端按需读取，
数据集不会复制进仓库或上传到 Git。

**仅用于本人可信的本地数据。** ES-MEOT 的对象数组使用 NumPy pickle 反序列化，不能打开未知来源的 NPY。不向公网或局域网开放服务；这个工作台没有用户鉴权，多标签页共用同一会话。

```bash
pip install -r requirements.txt
python main.py --host 127.0.0.1 --port 8765
```

已有 ES-MEOT 时，先在数据所在机器上预检，再去掉 `--check-dataset` 启动。视频和 ByteTrack 均可省略；只有雷达时可以查看轨迹和覆盖，不能验证跨传感器关联。

```bash
ROOT=/path/to/es-meot
python main.py --check-dataset --dataset-root "$ROOT" \
  --camera-tracks "$ROOT/output-keypoints-ByteTrack.npy" --video "$ROOT/video.mp4"
python main.py --dataset-root "$ROOT" \
  --camera-tracks "$ROOT/output-keypoints-ByteTrack.npy" --video "$ROOT/video.mp4"
```

预检不启动 HTTP 服务。标准输出的 JSON 只包含来源、计数、图像宽高和缺失通道，不含图像、路径或目标 ID。检查首帧、中间帧和末帧，样本中雷达或已声明的通道缺失时退出码为 1。`null` 为缺失或不可读，`0` 为已读取但无目标。清单引用数或视频帧数不是全量解码结果；按索引对齐也不能证明时钟同步。

远程 WSL 使用 SSH 隧道访问：

```bash
ssh -N -L 8765:127.0.0.1:8765 caius-wsl
# 浏览器打开 http://127.0.0.1:8765
```

在页面输入服务端的数据集目录；同步数据使用 `sync/`，ES-MEOT 原生数据
可由 `data/workbench_dataset.py` 读取 `radarTrack.npy` 和视频帧。交互步骤是：
BEV 点击雷达目标 → 相机点击对应底边中心 → 计算 Homography → 检查误差 → 导出 JSON。
左/右方向键可逐帧回放，`分析窗口` 会输出轨迹、关联指标和有效覆盖分析。

仓库中的 `data/supplemental/` 只保存作者自己制作的小型补充样例（例如
`calibration_points_example.json`），可直接提交用于回归和演示。下载得到的原始数据、
视频、Numpy 大文件和生成结果继续放在被忽略的 `data/raw/`、`data/interim/`、
`outputs/` 等目录，不随代码提交。

### ES-MEOT 标定流程

![ES-MEOT 标定流程：原始雷达与相机检测、RANSAC 拟合、后续帧与新 ID 留出验证](assets/esmeot_calibration_validation.svg)

流程示意：通过配置中的 K/D/R/T 将原始雷达 XYZ 投影到相机图像，筛选框内无歧义点对；
用前半段序列拟合 Homography，后半段未参与训练的相机 ID 用于验证。
标定输入不包含 `annotation.npy` 或 CATS 平面点，工具入口为 `tools/fit_esmeot_native.py`。

![ES-MEOT 自动点对留出误差：像素与米制中位数及 95 分位数](assets/esmeot_holdout_errors.png)

上图来自远程 ES-MEOT 实验的汇总统计：3,407 个训练内点，5,699 对留出样本，
覆盖 110 个未参与训练的相机 ID。像素误差与米制误差分别使用独立坐标轴，
柱状图只显示中位数和 95 分位数，不代表完整误差分布。
这是自动点对的有效平面映射残差；雷达目标中心与相机框底边存在尺寸偏差，
结果不能等同于独立人工点对或实测硬件外参的精度。

---

## 功能概览 / Features

| 功能 | 描述 |
|------|------|
| **数据加载** | 同步 JSON + 雷达 JSON + 图像 + 视觉检测 JSON 自动关联 |
| **点对标定** | 交互式选择雷达→图像对应点，RANSAC Homography 计算 |
| **车道线标定** | 绘制平行车道线自动估计消失点和 Pitch 角 |
| **轨迹可视化** | 雷达/相机多目标轨迹 BEV 显示、配对和回放 |
| **感知范围估计** | DBSCAN 去噪 + 栅格密度 + 轮廓提取 |
| **相机参数管理** | 相机内参 (K, 畸变系数)、外参、增强版 calibration.json |
| **视觉检测加载** | Vision JSON 加载、bbox 解析、bbox 底部中心反投影 BEV |
| **雷达-视觉匹配** | 图像门控 + BEV 门控 + 类别兼容 + Hungarian 最优匹配 |
| **关联评估指标** | radar_recall, radar_fp_rate, BEV 误差, 距离分箱, 车道分段, 栅格统计 |
| **有效感知区域** | 栅格 recall 分析 → 有效区域/盲区多边形 + JSON 导出 |
| **模拟数据** | 一键生成带 vision detection + association GT 的仿真数据集 |
| **JSON 导出** | 标定结果、评估指标和感知范围 JSON 标准输出 |

---

## 快速开始 / Quick Start

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行 Web 工作台

```bash
python main.py --host 127.0.0.1 --port 8765
```

### 生成模拟数据 (含视觉检测和关联 GT)

```bash
python tools/generate_mock_dataset.py --output mock_dataset --num_frames 200
```

### 自动化关联测试

```bash
python tools/auto_test_association.py --dataset mock_dataset
```

### 自动化评估测试

```bash
python tools/auto_test_evaluation.py --dataset mock_dataset
```

### 运行测试

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

### ES-MEOT 互操作与时间拟合

`data/es_meot_adapter.py` 只读取用户已经放置在本地的可信 ES-MEOT
`radarTrack.npy` 和 `config`。ES-MEOT 雷达坐标约定为 `x=lateral`,
`y=vertical`, `z=forward`，所以标定平面使用 `(x, z)`，不能把原始 `(x, y)`
误当成地面坐标。

```bash
python tools/fit_esmeot_time.py /path/to/es_meot --camera-fps 20 \
  --output outputs/esmeot_time_sync.json
```

从 ES-MEOT 原始 `config` 派生地面平面 Homography：

```bash
python tools/build_esmeot_homography.py /path/to/es_meot/config \
  --ground-height MEASURED_ROAD_Y_IN_METRES \
  --output outputs/esmeot_calibration.json
```

这是由 `K、R、T` 推导的物理初值，使用前必须用留出点对或轨迹残差验证；
它不会把“由配置推导”标成“人工标定已验证”。

实际 ES-MEOT 路面是倾斜的。可只用原始雷达 XYZ 和相机 ByteTrack 框，
通过配置的 XYZ 投影建立无歧义候选点对，再拟合有效平面映射：

```bash
python tools/fit_esmeot_native.py /path/to/es_meot \
  --camera-tracks /path/to/output-keypoints-ByteTrack.npy \
  --output outputs/esmeot_native_fit.json
```

此命令不读取 annotation 或 CATS；只用前半序列拟合，后半序列中未出现在
训练集的相机 ID 用于留出验证。输出像素/米误差、点对来源和限制，原始框使用
`(x1,y1,x2,y2)`。结果是 operational fit，雷达中心与车辆底边存在尺寸偏差，
自动点对残差不等价于独立人工标定精度。

路面高度必须来自测量或独立拟合；零平移且路面设为 `y=0` 会让平面经过
相机光心，无法反投影，工具会拒绝这种退化配置。派生 Homography 作用于
去畸变像素；原始像素必须先用同一个 K/D 去畸变。

该命令只拟合帧时钟映射，不会伪造硬件触发延迟，也不会把数据写入仓库。
`generate_mock_dataset.py` 现在会稳定导出有效的 `mock_matched_points.json`；
导出的点对只来自模拟真值，不代表真实 ES-MEOT 标定结果。

---

## 项目结构 / Architecture

```
RadarCamCalib/
│
├── main.py                         # Web 工作台入口
├── server.py                        # 标准库 HTTP + JSON API
├── web/index.html                   # 零构建依赖的 Canvas 界面
├── requirements.txt                # Python 依赖
├── README.md
│
├── data/                           # ① 数据层 — 数据加载与解析
│   ├── __init__.py                 #   统一导出接口
│   ├── data_models.py              #   核心数据结构 (dataclass)
│   ├── sync_loader.py              #   同步 JSON 解析器 (含 vision 支持)
│   ├── radar_loader.py             #   雷达 JSON 解析 + 中→英类别映射
│   ├── image_loader.py             #   图像加载 (OpenCV)
│   ├── sync_dataset.py             #   同步数据集封装
│   ├── workbench_dataset.py         #   Web 工作台适配同步/ES-MEOT 数据
│   └── es_meot_adapter.py           #   ES-MEOT NPY/config 读取
│
├── camera/                         # ② 相机参数层 — 内参/外参管理
│   ├── __init__.py
│   ├── camera_model.py             #   CameraModel 数据结构 + 投影/去畸变
│   └── camera_io.py                #   相机参数 JSON 读写 + 增强标定格式
│
├── calibration/                    # ③ 标定算法层 — 无 UI 依赖
│   ├── __init__.py
│   ├── homography_solver.py        #   Homography + RANSAC (cv2.findHomography)
│   ├── calibration_session.py      #   标定会话管理 (add_point → compute → result)
│   ├── projector.py                #   坐标投影 (Radar ↔ Image 双向)
│   └── calibration_io.py           #   标定结果 JSON 读写
│
├── vision/                         # ④ 视觉检测层 — 目标检测数据
│   ├── __init__.py
│   ├── vision_models.py            #   VisionObject / VisionFrame 数据结构 + bbox 工具
│   └── vision_loader.py            #   Vision JSON 加载解析
│
├── association/                    # ⑤ 雷达-视觉关联层 — Hungarian 匹配
│   ├── __init__.py
│   ├── association_models.py       #   Match / AssociationResult 数据结构
│   ├── gating.py                   #   图像/BEV/类别 门控函数
│   ├── cost_function.py            #   加权 BEV+像素 代价矩阵
│   ├── hungarian_matcher.py        #   scipy.linear_sum_assignment 匈牙利匹配
│   └── associator.py               #   完整匹配 Pipeline 编排
│
├── evaluation/                     # ⑥ 评估指标层 — 关联质量分析
│   ├── __init__.py
│   ├── eval_models.py              #   EvaluationResult / 距离分箱 / 车道 / 栅格模型
│   ├── metrics.py                  #   recall/FP/BEV误差/百分位数/距离分箱/车道/栅格
│   └── effective_range.py          #   有效感知区域 + 盲区多边形分析
│
├── trajectory/                     # ⑦ 轨迹处理层 — SQLite + 分析
│   ├── __init__.py
│   ├── trajectory_models.py        #   TrajectoryPoint, Trajectory 数据结构
│   ├── trajectory_builder.py       #   从 Sync 数据构建轨迹
│   ├── trajectory_filter.py        #   轨迹筛选 (短轨迹过滤、类别过滤)
│   └── trajectory_db.py            #   SQLite 数据库 (带 dataset hash 缓存)
│
├── range_estimation/               # ⑧ 感知范围估计层
│   ├── __init__.py
│   ├── point_filter.py             #   基础过滤 + DBSCAN 去噪
│   ├── density_grid.py             #   栅格密度分析
│   ├── contour_extractor.py        #   轮廓 → 多边形 + 面积计算
│   └── range_estimator.py          #   完整 Pipeline (一键调用)
│
├── visualization/                  # ⑨ 可视化层 — 纯 OpenCV, 无 Qt 依赖
│   ├── __init__.py
│   ├── color_map.py                #   颜色定义 (点对颜色、类别颜色)
│   ├── image_overlay.py            #   图像叠加 (雷达投影/bbox/匹配线)
│   ├── bev_renderer.py             #   BEV 渲染 (帧/轨迹/vision BEV/有效区域)
│   └── radar_drawer.py             #   高级雷达绘制工具
│
├── ui/                             # ⑩ 兼容层 — 纯业务状态机
│   └── operations.py               #   操作状态机 (点对/车道线/轨迹/关联模式)
│
├── export/                         # ⑪ 导出层
│   ├── __init__.py
│   └── json_exporter.py            #   JSON + 文本报告导出
│
├── tools/                          # ⑫ 工具
│   ├── generate_mock_dataset.py    #   模拟数据集生成器 (含 vision + association GT)
│   ├── auto_test_association.py    #   自动化关联准确率测试
│   └── auto_test_evaluation.py     #   自动化评估指标计算
│
├── tests/                          # ⑬ 测试 (100 cases)
│   ├── test_data.py                #   数据层测试
│   ├── test_calibration.py         #   标定算法测试
│   ├── test_camera_model.py        #   相机参数测试
│   ├── test_vision_loader.py       #   视觉检测测试
│   ├── test_association.py         #   雷达-视觉关联测试
│   ├── test_evaluation.py          #   评估指标测试
│   ├── test_effective_range.py     #   有效感知区域测试
│   └── test_mock_dataset.py        #   模拟数据集测试
│
└── assets/                         # 预览截图
```

---

## 架构设计 / Architecture Design

### 分层依赖关系

```mermaid
graph TD
    A[main.py] --> B[server.py]
    B --> W[web/index.html]
    B --> X[data/workbench_dataset.py]
    B --> C[data/]
    B --> D[calibration/]
    B --> E[trajectory/]
    A --> K[association/]
    B --> C
    B --> D
    B --> K
    W --> C
    D --> C
    E --> C
    K --> D
    K --> L[vision/]
    L --> C
    M[evaluation/] --> K
    M --> L
    M --> D
    N[camera/] --> D
    G[export/] --> D
    G --> C
    H[tools/] --> C
    H --> K
    H --> M
```

### 核心原则

1. **分层解耦** — `data/` `calibration/` `trajectory/` `range_estimation/` `camera/` `vision/` `association/` `evaluation/` 无界面依赖，可独立 import 和测试
2. **浏览器工作流** — 点对标定 / 轨迹回放 / 雷达-视觉关联通过 Canvas 和 JSON API 完成
3. **按窗口分析** — 浏览器只分析明确指定的帧窗口，轨迹数据库工具可单独使用
4. **中文兼容** — 雷达 JSON 中文类别 (`机动车` `行人` `非机动车`) 自动映射为英文

---

## 操作流程 / Workflow

### 1. 先核对来源，再拟合

- **没有数据集**：用 `data/supplemental/calibration_points_example.json` 验证导入、拟合和导出。它是作者制作的 8 对示例点，不能套到任意实测视频上。
- **有同步清单**：输入包含 `sync/` 的根目录。带 `mock_dataset_config.json` 的目录标为 `mock`，其他标为 `sync`。该标签描述文件布局，不验证采集真实性。
- **有原生 ES-MEOT**：根目录内有 `radarTrack.npy` 且没有指定的同步目录。使用横向 x、前向 z 作为地面坐标，页面统一按 x/y（米）显示。核对录像、检测框和雷达帧的时间关系，不要直接假设第 i 帧已同步。

在 BEV 选雷达点，在相机图选择同一目标的底边中心。至少要有四对不同且不共线的点，尽量覆盖近远和左右。四对恰好够解单应矩阵，不能凭它们接近零的残差判断精度。先查看内点和逐行残差，再检查异常对应关系。点对改动会清除原拟合，重新计算后才能导出。

### 2. 读懂误差与关联

`quality.scope=fit_only`：均值为 RANSAC 内点均值，P95 和最大误差覆盖全部点对，阈值和误差单位均为像素。这些不是独立验证误差。导出文件包含坐标和拟合结果，仍应按项目数据管理。

窗口分析使用半开区间 `[start, end)`，默认步长 1，单次最多 2,000 个采样帧。`metrics.radar/vision` 是所有可读取目标计数；`paired` 仅统计两个通道均可读取的帧，空检测可计入，缺失文件不记为检测失败。

- `radar_recall` = 匹配数 / `paired.vision`，`radar_fp_rate` = 1 − 匹配数 / `paired.radar`。后者只是**未匹配雷达比例**，不是用人工真值测得的误报率。未拟合、没有视觉参考或分母为零时对应指标为 `null`。
- 有效区域和盲区以视觉框底边中心的反投影格为基准。匹配前后即使跨格，同一个视觉观测也只在原格中计算一次。雷达观测范围仍以实际雷达坐标计数。低样本格不标为盲区。

### 3. 本地 JSON API

| 方法 | 路径 | 内容 |
|---|---|---|
| GET | `/api/health`、`/api/session` | 服务状态、当前会话与 `source`、`point_source` |
| POST | `/api/load` | `dataset_root`，可选 `sync_folder`、`camera_tracks`、`video`；首帧预览成功才替换会话 |
| GET | `/api/frame?index=0` | 切换帧；`available` 区分缺测与有效空帧，`reference_time` 是雷达或同步清单参考时间，不是相机采集时钟 |
| POST | `/api/points` | 一对 `radar_point: {x,y}` 与 `image_point: {u,v}` |
| POST | `/api/points/replace`、`/api/points/clear` | 替换为 `matched_points` 列表或清空。旧文件中的残差、内点标记不会复用 |
| POST | `/api/calibrate` | `ransac_threshold` 正数，默认 5 px |
| POST | `/api/analyze` | 整数 `start`、`end`、`step`，按窗口返回轨迹、匹配和覆盖统计 |
| GET | `/api/export` | 当前有效拟合的 H、逆矩阵、点对、来源与误差 |

### 4. CLI 自动化测试

```bash
# 生成带 GT 的模拟数据集
python tools/generate_mock_dataset.py --output mock --num_frames 200

# 关联准确率测试 (对比 GT)
python tools/auto_test_association.py --dataset mock

# 评估指标 + 有效感知区域
python tools/auto_test_evaluation.py --dataset mock
```

---

## 数据格式 / Data Formats

### Sync JSON (`sync/*.sync.json`)

```json
{
  "sync_batch": 0,
  "batch_size": 3,
  "sensors": [...],
  "sensor_data": [
    {"channel_id": 0, "sensor_id": 1, "data_type": "image", "data_path": "image/xxx.jpg"},
    {"channel_id": 1, "sensor_id": 2, "data_type": "radar", "data_path": "radar/xxx.json"},
    {"channel_id": 2, "sensor_id": 3, "data_type": "vision_detection", "data_path": "vision/xxx.json"}
  ]
}
```

### Vision JSON (`vision/*.vision.json`) 🆕

```json
{
  "sensor_id": 3,
  "frame_index": 0,
  "time_stamp": 1700000000000,
  "image_path": "image/xxx.jpg",
  "objects": [
    {"id": 1, "track_id": 10, "class": "vehicle", "bbox": [100, 200, 300, 400], "score": 0.92}
  ]
}
```

### Association GT (`association_gt/*.association_gt.json`) 🆕

```json
{
  "frame_index": 0,
  "num_radar": 3,
  "num_vision": 4,
  "matches": [
    {"radar_idx": 0, "vision_idx": 1, "gt_id": 42}
  ]
}
```

### Enhanced Calibration JSON (v2.0) 🆕

```json
{
  "version": "2.0",
  "calibration_type": "radar_to_camera_homography",
  "homography": [[...], [...], [...]],
  "inverse_homography": [[...], [...], [...]],
  "camera_parameters": {
    "camera_matrix": [[fx,0,cx],[0,fy,cy],[0,0,1]],
    "distortion_coefficients": [k1,k2,p1,p2,k3],
    "image_size": {"width": 1920, "height": 1080}
  },
  "matched_points": [...],
  "mean_reprojection_error": 2.34
}
```

### Evaluation Results JSON 🆕

```json
{
  "radar_recall": 0.85,
  "radar_fp_rate": 0.15,
  "mean_bev_error": 3.2,
  "distance_bins": [
    {"range_str": "0-30m", "recall": 0.95, "mean_bev_error": 1.5}
  ],
  "effective_detection_area": {
    "observed_cells": 120,
    "effective_cells": 85,
    "blind_zone_cells": 10
  }
}
```

---

## 扩展指南 / Extension Guide

### 添加新的数据源

1. 在 `data/` 中创建新的 loader (如 `lidar_loader.py`)
2. 在 `data/data_models.py` 中定义对应的 dataclass
3. 在 `data/sync_dataset.py` 中添加加载逻辑
4. 在 `data/__init__.py` 中导出

### 添加新的标定算法

1. 在 `calibration/` 中创建新的 solver (如 `pnp_solver.py`)
2. 实现统一接口: 输入点对 → 输出 `CalibrationResult`
3. 在 `calibration/calibration_session.py` 中添加 solver 选择

### 添加新的可视化

1. 在 `visualization/` 中创建新的 renderer
2. 纯 OpenCV 或 Canvas 实现，不依赖桌面 UI 工具包
3. 在 `web/index.html` 中添加图层，并通过 `server.py` 提供数据

### 添加新的 UI 模式

1. 在 `web/index.html` 中添加工具状态和 Canvas 交互
2. 在 `server.py` 中增加一个小型 JSON API
3. 保持算法层不感知界面

### 替换轨迹存储后端

当前使用 SQLite (内存或文件)，如需替换：
1. 在 `trajectory/trajectory_db.py` 中实现新的后端类
2. 保持 `get_trajectory()`, `get_all_trajectories()` 等接口不变
3. `main.py` 中替换 `TrajectoryDB()` 的实例化

---

## 模块使用示例 / API Examples

### 加载数据集

```python
from data import SyncDataset

ds = SyncDataset()
ds.load("path/to/dataset")
print(f"Loaded {ds.num_frames} frames")

# 获取当前帧数据
img = ds.get_image()      # ImageFrame or None
radar = ds.get_radar()    # RadarFrame or None
vision = ds.get_vision()  # VisionFrame or None  🆕
```

### 计算标定

```python
from calibration.calibration_session import CalibrationSession

session = CalibrationSession()
session.add_point(radar_x=3.5, radar_y=42.0, image_u=640, image_v=400)
# ... 添加至少4个点对
result = session.compute()
print(f"Mean error: {result.mean_error:.2f} px")
print(f"Homography:\n{result.H}")
```

### 雷达-视觉关联 🆕

```python
from association.associator import associate_radar_vision

result = associate_radar_vision(radar_objects, vision_objects, H, H_inv)
print(f"Matches: {result.num_matches}")
print(f"Unmatched radar: {result.num_unmatched_radar}")

for m in result.matches:
    print(f"  R{m.radar_idx} ↔ V{m.vision_idx} (cost={m.cost:.3f})")
```

### 评估指标 🆕

```python
from evaluation.metrics import compute_association_metrics

metrics = compute_association_metrics(result, radar_objs, vision_objs, H_inv)
print(f"Recall: {metrics.radar_recall:.2%}")
print(f"FP Rate: {metrics.radar_fp_rate:.2%}")
print(f"Mean BEV Error: {metrics.mean_bev_error:.2f}m")
```

### 有效感知区域 🆕

```python
from evaluation.effective_range import compute_effective_detection_area

area = compute_effective_detection_area(all_matches, all_vision, all_radar, H_inv)
print(f"Effective cells: {area['stats']['effective_cells']}")
print(f"Blind zone cells: {area['stats']['blind_zone_cells']}")
```

### 投影雷达到图像

```python
from calibration.projector import project_radar_to_image, project_single_point
import numpy as np

# 批量投影
pts = np.array([[3.5, 42.0], [-2.0, 60.0]])
projected = project_radar_to_image(pts, result.H)

# 单点投影
u, v = project_single_point(3.5, 42.0, result.H)
```

### 轨迹数据库

```python
from trajectory import TrajectoryDB

db = TrajectoryDB()  # 或 TrajectoryDB("cache.db") 持久化

# 加载 (自动缓存，同数据集不重复加载)
count = db.load_all_radar_files("path/to/dataset")

# 查询
ids = db.get_all_target_ids()
traj = db.get_trajectory(target_id=42)  # [(frame_id, x, y), ...]
```

### 感知范围估计

```python
from range_estimation.range_estimator import estimate_radar_range
import numpy as np

points = np.array(...)  # Nx2 所有轨迹点
result = estimate_radar_range(points)
# result["range_polygons"] → 范围多边形列表
```

---

## 技术栈 / Tech Stack

- **Python 3.10+**
- **Python 标准库 HTTP** — 轻量本地服务
- **HTML Canvas** — 浏览器可视化与点选
- **OpenCV** — image processing, homography, contour extraction
- **NumPy** — numerical computation
- **scikit-learn** — DBSCAN clustering
- **SciPy** — Hungarian matching (linear_sum_assignment)
- **SQLite** — trajectory database (built-in)

## License

MIT
