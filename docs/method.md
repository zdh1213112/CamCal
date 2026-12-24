# EGO 四目求解原理与结果判读

[返回首页](../README.md) · [通用相机模型与输出](general.md#结果判读) · [实机采集](capture.md) · [仿真验证](gazebo.md)

## 板间位姿如何处理

设相机编号为 i、同步帧为 t、板号为 b、交点为 j。五面默认流程对每个有效的时间与板号组合，分别估计一个变换 $B_{t,b}$，将板内点变换到 cam_0 坐标系。预测像素为

$$
\hat u_{i,t,b,j}=\pi_{KB4}(K_i, T_{i\leftarrow 0} B_{t,b} P_{b,j}).
$$

同一时刻看到同一块板的相机共享 $B_{t,b}$。求解器不使用工装标称夹角、板间距离或 Gazebo 的运动真值。只有在相机参数求解完成后，才统计翼板相对中板的位姿。这样可以避免固定错误的板间变换，但无法消除板面翘曲、尺寸偏差、同步误差或缺乏共视带来的误差。

## 从像素到内外参

1. [检测器](../camcal/fixture.py)在原始图像中查找全局 ArUco ID，排除重复码，按 50 个一组换算板内 ID。用相邻码的局部单应性插值，细化棋盘交点。单个板面最多 81 个交点，每次至少需要 10 个，横纵各覆盖至少 3 行或列。
2. 棋盘坐标原点位于有效区域左上外角，x 向右，y 向下。OpenCV 4.12 的检测结果先转换为原工装的交点编号，0 靠近左下角，72 靠近左上角。只转换编号，保留测量到的像素坐标。[KB4 反投影](../camcal/geometry.py)将像素转为光线，再投到局部透视平面做 PnP 初始化。
3. [EGO 适配器](../ego_calibration/solve.py)调用[共用优化器](../camcal/bundle.py)，以 cam_0 固定参考。四路各有 fx、fy、cx、cy 和 k1–k4，另有三组相对外参，共 50 个相机参数。独立板位姿作为额外变量。默认 [Ceres 后端](../camcal/ceres_backend.py)使用软损失和较弱的出厂内参先验。设置 `EGO_SOLVER=scipy` 可使用 SciPy 求解。
4. 按有效时间组每五组留出一组，同一时刻的各板一起划分。验证时固定相机参数，仅重估各次板位姿。独立验证录像使用自己的原始观测，与拟合段分开处理。

EGO 使用设备提供的 KB4 初值。通用 `mono`、`rig` 在没有厂商内参时可使用[分阶段初始化](general.md#五面初始化与异常交点)。EGO 五面流程加 `--filter-corners` 可在训练组复核孤立异常交点。留出组和独立录像遇到大残差时只用 RANSAC 恢复位姿初值，评分仍使用全部通过几何检查的原始交点。无法定位的验证板面会报错。

## 坐标和文件

| 相机 | 位置 | 视频流 |
| --- | --- | --- |
| cam_0 | 前左，参考坐标系 | left |
| cam_1 | 前右 | right |
| cam_2 | 右侧 | right_side |
| cam_3 | 左侧 | left_side |

候选 YAML 使用 $X_i=R_i X_0+t_i$，平移单位为**毫米**。光学坐标 x 向右、y 向下、z 向前。求解器内部和板间诊断中的平移单位为**米**。相机中心在参考系中的坐标为 $-R_i^T t_i$。

| 输出文件 | 查看内容 |
| --- | --- |
| `train/observations.json`、`check/observations.json` | 时间戳、配置、原厂初值、板号、板内交点与像素 |
| `cal/candidate.yaml` | 四路候选内外参 |
| `cal/report.json` | 拟合与留出时间组、同板共视次数、交点凸包占比、逐路误差和警告 |
| `cal/board_diagnostics.json` | 独立多板模式下，相对中板的位姿及离散程度 |
| `comparison.json` | 额外提供第二段录像时，原厂及候选参数在该段的误差 |

## 检查结果

- **共视不足**。多位姿模式至少需要 12 组有效观测，每路至少有 8 组拟合和 2 组留出。拟合时用至少 3 个不同时间点的同板共视建立连接，四路应连通。一直静止或只让不同相机分别拍到不同板面都不够。
- **边缘覆盖不足**。检查 `hull_fraction`，低于 50% 会提示。该数值是全部交点凸包与图像面积之比，不能反映凸包内采样是否均匀。优先补拍镜头外圈和侧向视角。
- **误差和尺度**。比较每路独立验证的 RMS 与 P95，检查焦距及 KB4 单调性警告。再重复采集，比较各次外参及已知距离的三角测量结果。程序内阈值仅用于筛查。候选文件不包含完整厂商附件，保留原厂文件。
- **交点与覆盖**。`cal/report.json` 的 `outlier_corners` 记录剔除点所在时间组、相机、板号、交点 ID 和像素。`unlocalized_panels` 列出未定位的训练板面。各路 `angular_errors` 给出 0–30°、30–60°、60–85°、≥85° 的点数、RMS 和 P95。某个分区没有观测时，两种误差均为 `null`。
- **新旧参数对照**。传入 `--baseline` 和第二段录像后，查看 `comparison.json` 的 `baseline_comparison`。每路及每个有观测的鱼眼分区都用相同验证交点评分，分区按旧内参固定。误差升高会标记 `review`。`no_regression` 只表示已比较的误差未升高，还要检查顶层 `status`、`training_warnings` 和 `warnings`。`parameter_change` 给出[内外参变化](general.md#与已有参数对照)。`factory` 和 `candidate` 分别列出原厂与候选参数的验证统计。

## 分步复现

适用于五面 ChArUco。单屏实拍请使用带 `--screen-mm` 的主入口。分步模式默认按固定间隔抽帧，主入口则对整段均匀抽样。

```bash
python -m ego_calibration.capture recordings/train --target charuco --step 15 --limit 120 --out runs/train
python -m ego_calibration.solve runs/train/observations.json --out runs/cal
python -m ego_calibration.capture recordings/check --target charuco --step 15 --limit 120 --out runs/check
python -m ego_calibration.evaluate runs/check/observations.json runs/cal/candidate.yaml --out runs/validation
```
