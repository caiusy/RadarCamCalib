# RadarCamCalib · 雷达相机标定工作台

离线标定、双传感器回放与残差检查。画面、鸟瞰图、点对表及时间线联动；可以审查内点、外点、数据缺测和输出来源。

## 三步体验

```bash
python -m pip install -r requirements.txt
python main.py --host 127.0.0.1 --port 8765
```

1. 打开 <http://127.0.0.1:8765>，点「打开合成演示」。
2. 拟合预置点对，检查哪两对被拒绝；删点或撤销后再拟合。
3. 切到回放，定位缺相机或缺雷达的帧，再从诊断页导出当前有效结果。

演示完全在内存中生成，无需下载图像、模型或数据。演示残差只说明程序路径正常，不能作为硬件标定误差。

## 使用本地数据

```bash
python main.py --check-dataset --dataset-root /path/to/sample
python main.py --port 8765 --dataset-root /path/to/sample
```

支持同步清单目录，以及有显式来源的雷视回放清单。读取 NumPy 对象数组时只打开自己验证过的可信输入。本机 Web 服务没有共享鉴权，请保留 loopback 绑定。

- [合成演示及公开 Boreas 试例](docs/public-and-synthetic-replay.md)：可选下载 8 对公开的相机和雷达记录，逐文件校验。雷达扫描峰不当作目标或独立点对，不计算关联质量。
- **标定**：选择独立的雷达与图像点，至少四个非共线点对；检查重投影误差和离群点。修改点对使旧拟合失效。
- **回放**：画面、BEV、原始参考时间与可用传感器状态同步展示。有效空帧与不可读通道不混报。
- **诊断**：分析明确范围的窗口、查看覆盖并导出当前结果。拟合残差不是独立验证误差，按帧对应也不证明硬件同步。

原始数据、生成的回放和标定导出只保留在本机。仓库的演示由代码生成。

## 测试

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
