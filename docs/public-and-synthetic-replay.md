# 开箱演示与公开双传感器回放

## 先用合成演示体验

```bash
python main.py --port 8765
```

打开页面点击「打开合成演示」。画面、轨迹、点对和缺帧全部由程序独立生成，不访问网络或写入样本文件。演示长 96 帧（80 ms 一帧），在帧 38–39 缺相机画面及观测、帧 63 缺雷达。预置 12 对点中有两对故意错配：用 5 px 阈值拟合，应看到 10 个内点、2 个外点。可以点击残差表定位，删除或撤销后再计算；拟合一旦过期就不允许导出。这个结果只验证操作链路。

## 可选：真实公开雷达与相机组合

[Boreas 官方数据](https://registry.opendata.aws/boreas/) 由 University of Toronto ASRL 采集，使用 [CC BY 4.0](https://github.com/utiasASRL/pyboreas/blob/master/DATA_LICENSE.md)。这里固定取其示例序列的 8 对图像与扫描，外加 3 份官方标定矩阵，不要求全量下载。下载约 31 MB，逐个校验 SHA-256，不把样本写进仓库。

```bash
OUT="$HOME/boreas-replay-review"
python tools/fetch_boreas_example.py "$OUT"
python tools/prepare_boreas_replay.py "$OUT"
python main.py --check-dataset --dataset-root "$OUT"
python main.py --port 8765 --dataset-root "$OUT"
```

准备脚本不会覆盖已有导出。输出的 `boreas_replay.json` 给本工作台，也会生成供离线对比的 `scene.jsonl`、`scene.manifest.json` 和 `video.avi`。这些输出与 `raw/` 都只保留在样本目录。使用自行下载的同一示例序列时，参照 [Boreas 数据规范](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md) 将原文件放在 `raw/{camera,radar,calib}/`。

- **看时间差**：界面显示相机时间减雷达扫描中点时间。绝对偏差的 P95 使用最近秩。最近时间戳配对不等于硬件同步；单个波束的采样时间也会偏离扫描中点。
- **看图像投影**：雷达回波用真实强度局部峰，采用官方名义外参、雷达平面零高度，不含逐波束运动补偿。名义投影只用于目视诊断。
- **不要拿这些点做精度评估**：回波不是检测结果、连续跟踪目标或独立点对。此模式不计算标定拟合和目标级关联指标；不把没有检测通道当成零检出。
