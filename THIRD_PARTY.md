# 第三方来源

## 复用的代码

[ego-apriltag](https://github.com/zdh1213112/ego-apriltag) 基于 AprilRobotics/apriltag。本仓库从其版本 `93d9188db3857f145d7cf4637fbd0170cd3131d1` 中的 `scripts/track_ego_apriltag.py` 提取了 KB4 几何、相机附件读取和时间同步逻辑，并适配了 `scripts/ego_mcap.py`。对应文件为 `camcal/geometry.py`、`ego_calibration/camera.py`、`ego_calibration/recording.py` 和 `ego_calibration/mcap_reader.py`。原始许可和声明见 [licenses/ego-apriltag.txt](licenses/ego-apriltag.txt)。

[Fisheye_ChArUco_Calibration](https://github.com/zdh1213112/Fisheye_ChArUco_Calibration) 的版本 `83714cec7cb54dbbb88cfbc9d78273579cc9f804` 提供了单目标定的界面、设备枚举、棋盘检测和图像矫正代码。适配后的文件位于 `camcal/gui.py`、`camcal/camera_devices.py`、`camcal/targets.py` 和 `camcal/rectify.py`。许可和版权声明见 [licenses/fisheye-charuco.txt](licenses/fisheye-charuco.txt)。原始照片和设备参数不随本项目发布。

## 运行依赖与设计参考

| 项目 | 用途 |
| --- | --- |
| [OpenCV](https://github.com/opencv/opencv) 与 [opencv_contrib](https://github.com/opencv/opencv_contrib) | ChArUco、ArUco、PnP、亚像素交点与视频解码 |
| [SciPy](https://github.com/scipy/scipy) | 通用多目优化与空间旋转 |
| [Qt for Python](https://www.qt.io/qt-for-python) | PySide6 单目桌面界面、全屏显示和可选 SVG 测试 |
| [Ceres Solver](https://github.com/ceres-solver/ceres-solver) 和 [pyceres](https://github.com/cvg/pyceres) | 非线性最小二乘求解 |
| [Gazebo](https://github.com/gazebosim/gz-sim)、[Embree](https://github.com/RenderKit/embree)、[Assimp](https://github.com/assimp/assimp) | 场景、光线求交和网格加载 |
| [MultiCal](https://github.com/oliver-batchelor/multical) | 参考多板配置及 ChArUco 编码偏移设置 |
| [Kalibr](https://github.com/ethz-asl/kalibr) | AprilGrid 与 camchain 对照格式 |
| [camera_calibration](https://github.com/puzzlepaint/camera_calibration) | 多相机标定研究参考 |

Python 依赖列表见 [requirements.txt](requirements.txt) 和 [requirements/](requirements/)。参考仓库、厂商 SDK、原始 URDF、STL、设备参数和录像均未随项目分发。上述第三方声明只对应相关代码与依赖。
