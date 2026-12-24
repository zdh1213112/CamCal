# Gazebo 五面标定

[返回首页](../README.md) · [实机采集](capture.md) · [求解原理](method.md)

在 Gazebo Fortress 中移动整副四目头环。插件从场景网格、棋盘纹理和传感器位姿生成同步的鱼眼图像，随后使用与实拍相同的 OpenCV 交点检测和 Ceres 求解。仿真结果只用于验证算法。

## 环境

先在项目根目录按[安装说明](../README.md#安装)激活 Python 3.12 环境。本机验证使用 Ubuntu 22.04 和 Gazebo Fortress 6.16。以下命令假设 apt 已配置提供对应版本的软件源。Python 的 OpenCV 包与编译 C++ 插件所需的开发包需分别安装。

```bash
sudo apt-get update
sudo apt-get install build-essential cmake ffmpeg libopencv-dev libassimp-dev \
  ignition-tools libignition-gazebo6-dev libignition-gazebo6-plugins \
  libignition-transport11-dev libignition-plugin-dev
bash gazebo/setup.sh --demo
ign sdf -k gazebo/ego_charuco.sdf
```

脚本将缺失的 Embree 3、开发头文件和 TBB 运行库下载并解包到 `.deps/embree/`，在 `.deps/gzbuild/` 构建插件，并生成 `gazebo/assets/` 与 `gazebo/ego_charuco.sdf`。脚本用当前 `PATH` 中的 `python3` 生成场景。激活 `camcal` 后可用 `command -v python3` 核对路径，也可显式指定 `PYTHON=/path/to/python bash gazebo/setup.sh --demo`。路径变化后重新构建。生成文件包含本机路径，已排除在版本控制之外。

## 运行

| 命令 | 行为 |
| --- | --- |
| `bash gazebo/launch.sh` | 打开三维视图并循环播放运动轨迹 |
| `EGO_GZ_MANUAL=1 bash gazebo/launch.sh` | 停用自动运动，在工具栏中移动或旋转头环 |
| `python calibrate.py gazebo` | 启动独立的无窗口服务，完成两次采集、标定和评估 |

交互预览不保存标定数据。演示模型的实体名为 `demo_rig`，本地头环名为 `tn2610`。在 Image Display 中可选择 `/ego/cam_0/image` 到 `/ego/cam_3/image`。仅在有订阅者或正在采集时才生成鱼眼图像。CPU 光线追踪的实际耗时与仿真时钟不同。

自动运行会创建 `runs/gazebo_日期_时间/`。可用 `--out runs/demo_01` 指定新目录。若在采集期间中断，可在代码和场景未变时使用 `python run_gazebo.py --resume runs/demo_01`。已经有 `cal/` 时请用新目录。程序保留交点与报告，逐帧清理原始图像和临时视频帧。

## 接入本地 EGO 模型

没有设备文件时使用 `--demo` 即可。真实外壳需要本地的 tn2610 URDF、对应网格以及同一设备的 EGOViewer 四目 KB 标定 YAML。URDF 中各相机应由固定关节连接到 base_link，保留原始包的 urdf 和 meshes 目录布局。

```bash
bash gazebo/setup.sh --urdf /path/to/tn2610/urdf/tn2610.urdf \
  --calibration /path/to/recording/calibration_camera.yaml
python run_gazebo.py
```

常用路径可以写入仅本机使用的 `gazebo/local.json`，键为 `urdf` 和 `calibration`，值为两个文件的绝对路径。无参数的 `bash gazebo/setup.sh` 优先使用该文件，缺少该文件时采用通用模型。`--demo` 始终选择通用模型。切换场景后按需重新生成。

生成器按相机中心及朝向核对网格与光学坐标系，映射记录在 `gazebo/assets/rig.json`。使用本地参数只会改变虚拟相机的真值，测量实际头环仍需[实机拍摄](capture.md)。

## 示例结果

![Gazebo 中四路鱼眼相机检测到的五面 ChArUco 棋盘交点](images/detections.png)

以下复测使用 Python 3.12、OpenCV 4.12 和 Ceres。通用模型采用[合成四目参数](../ego_calibration/demo.py)，分辨率为 1600 × 1200。两条轨迹的仿真步长为 50 ms。求解初值加入了内参和外参扰动。第一段 36 组中 29 组拟合、7 组留出，下表使用另一路径的 20 组独立验证数据。不同版本与平台可能产生小幅差异。

| 相机 | 初值 RMS / px | 标定后 RMS / px | P95 / px | 平移误差 / mm | 旋转误差 / ° | 拟合覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cam_0 | 3.300 | 0.339 | 0.581 | 参考 | 参考 | 79.6% |
| cam_1 | 4.037 | 0.339 | 0.581 | 0.058 | 0.0065 | 79.8% |
| cam_2 | 3.431 | 0.232 | 0.414 | 0.051 | 0.0043 | 56.8% |
| cam_3 | 3.347 | 0.234 | 0.416 | 0.043 | 0.0070 | 64.8% |

平移误差取变换平移分量与真值之差的范数。插件模拟几何遮挡、纹理与轻微模糊，未完整模拟真实曝光、运动模糊、机械变形和设备时钟误差。实机验收需另外采集。

- `README.md` 给出本次运行汇总，`train.mp4` 和 `check.mp4` 以四分之一仿真速度回放。视频带交点标记且经过降采样。
- 两段各有 `head_poses.csv` 与 `observations.json`，可核对时间、位姿和求解输入。
- `simulation_truth.json` 记录模型来源、资产摘要及仿真真值，`truth_comparison.json` 给出内外参误差。
- `cal/candidate.yaml` 标有 `simulation_only: true`，仅供仿真使用。
