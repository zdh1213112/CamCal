# CamCal · 五面 ChArUco 相机标定

用同一套五面工装标定单目、双目、多目和 EGO 四目相机。支持照片和视频，同一组相机可混用针孔与 KB4 鱼眼镜头。

[标定板 PDF（A2，5 页）](boards/EGO-4B_ChArUco_420mm_A2.pdf) · [工装尺寸图](boards/fixture_charuco_420.svg) · [快速开始](#快速开始) · [标定架构](#标定架构) · [Gazebo 仿真](docs/gazebo.md)

<p align="center">
  <img src="docs/images/fixture.png" width="460" alt="Gazebo 中的五面 ChArUco 工装与四目头环">
</p>

## 拍摄要点

五块板的 ArUco 编号各不相同。程序按拍摄时刻分别估计每块板的位姿，**无需测量板间夹角和距离**。

- **打印五个不同的板面。** 按 100% 原尺寸打印，裁好后每块 420 × 420 mm，方格 40 mm，码长 32 mm。实测横、纵各十格都应为 400 mm。[打印与装配](docs/capture.md#五面工装)
- **不必每帧拍全五块板。** 只拍到局部也可以。单块板至少要有 10 个有效棋盘交点，跨至少 3 行和 3 列且不共线。改变距离和倾角，让交点覆盖画面中心和边缘。
- **多目要有同板共视。** 用于连接的每对相机至少要有 3 组同步标定帧。每组中两路要拍到同一块板，可以各拍一半。不同相机对可分时拍摄，最终要连通所有相机。[四目拍摄示例](docs/capture.md#如何安排四目共视)

## 安装

以下命令在仓库根目录运行。已在 Ubuntu 22.04、Python 3.12、OpenCV 4.12 上验证。[升级旧环境与其他安装方式](docs/development.md#环境维护)

### 首次安装

用 Conda 创建 `camcal` 环境。使用 Mamba 时，将命令中的 `conda` 换成 `mamba`。

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 conda env create -f environment.yml
```

### 激活和检查

```bash
conda activate camcal
python calibrate.py --help
```

## 快速开始

以下命令默认使用五面工装。请使用未经矫正的原始画面，把示例路径换成自己的数据，`--out` 指向新目录。若用针孔镜头，请把 `mono` 或 `rig` 命令中的 `fisheye` 换成 `pinhole`。

### 单目

传入一段原始视频或一个照片目录。也可以打开[实时采集界面](docs/general.md#实时采集)拍照标定。

```bash
python calibrate.py mono recordings/lens.mp4 --model fisheye --out runs/mono
```

### 双目或多目

将 `left.mp4`、`left.csv`、`right.mp4`、`right.csv` 放入 `recordings/pair/`。每路 CSV 的 `timestamp_us` 列逐帧记录同一时钟下的曝光时间（微秒）。下例以左相机为参考。

```bash
python calibrate.py rig recordings/pair --model fisheye --reference left \
  --timestamps --out runs/pair
```

[时间戳格式](docs/general.md#时间戳配对) · [同步照片、按帧号配对与混合镜头](docs/general.md#双目与多目)

### EGO 四目

传入完整的 [EGOViewer 会话目录](docs/capture.md#录制数据)或[支持的 MCAP 文件](docs/capture.md#mcap-输入)。第一段用于标定和留出验证，第二段换轨迹独立验证。只有一段时省略 `recordings/check`。

```bash
python calibrate.py ego recordings/train recordings/check --out runs/ego
```

没有设备时，可以[在 Gazebo 中移动四目头环并运行标定](docs/gazebo.md#环境)。

## 查看结果

文件都在 `--out` 指定的目录下。外参平移在 `rig.json` 中用**米**，在 EGO 的 YAML 中用**毫米**。

| 入口 | 参数文件 | 质量报告 |
| --- | --- | --- |
| [单目](docs/general.md#单目标定) | `intrinsics.json` | `quality.json` |
| [双目或多目](docs/general.md#结果判读) | `rig.json`、`相机名/intrinsics.json` | `quality.json` |
| [EGO 四目](docs/method.md#检查结果) | `cal/candidate.yaml` | 留出验证看 `cal/report.json`<br>独立验证看 `comparison.json` |

先看报告顶层的 `status` 和 `warnings`。`review` 需要复核，`not_checked` 尚未独立验证，`checked` 表示独立验证未触发警告。鱼眼还要看边缘分区的交点数、RMS 和 P95。**没有观测的区域无法判断精度。**

`mono` 和 `rig` 用 `--check` 传入独立录像。加 `--baseline` 可[对照旧版参数](docs/general.md#与已有参数对照)。实机验收还需换轨迹复拍，用已知距离核对尺度。仿真结果仅用于验证流程。

## 标定架构

```mermaid
flowchart TD
    board["五面 ChArUco<br/>标定工装"] --> detect["OpenCV<br/>识别板号<br/>提取棋盘交点"]
    detect --> core["统一标定与优化<br/>默认 Ceres<br/>可选 SciPy"]
    core --> mono["单目<br/>内参与畸变"]
    core --> stereo["双目<br/>内参与畸变<br/>相机间外参"]
    core --> multi["多目<br/>内参与畸变<br/>相机间外参"]
    core --> ego["EGO 四目<br/>内参与畸变<br/>相机间外参<br/>留出验证<br/>可选独立验证"]
```

[单板与棋盘格](docs/general.md#标定板) · [屏幕单板](docs/capture.md#屏幕单板) · [去畸变](docs/general.md#去畸变) · [求解原理](docs/method.md) · [AprilGrid 与 Kalibr](docs/aprilgrid.md) · [代码与测试](docs/development.md) · [第三方来源](THIRD_PARTY.md)
