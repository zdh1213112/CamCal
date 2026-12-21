# 开发、复现和数据管理

[返回首页](../README.md) · [算法说明](method.md) · [第三方来源](../THIRD_PARTY.md)

## 环境维护

首次使用请按[安装说明](../README.md#安装)创建 `camcal`。默认环境通过 [environment.yml](../environment.yml) 复用 [requirements/all.txt](../requirements/all.txt)，它包含核心依赖和桌面、屏幕、MCAP、打印四组可选依赖。调整 Python 包版本时修改对应的 requirements 文件。

### 更新现有环境

在仓库根目录选择一条命令。更新完成后重新激活环境。

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 mamba env update -n camcal -f environment.yml
# 或
env -u PYTHONPATH PYTHONNOUSERSITE=1 conda env update -n camcal -f environment.yml
```

```bash
conda activate camcal
python -m pip check
python -c "import sys, cv2; print(sys.executable, cv2.__version__, cv2.__file__)"
```

确认 Python 和 `cv2` 都来自当前环境。激活时如果看到覆盖 `PYTHONPATH` 的提示，这是环境临时隔离 ROS 路径的结果。`camcal` 也会停用用户级 Python 包，并将 OpenBLAS 和 OpenMP 线程数设为 1。退出环境后原变量恢复。旧环境如未读入这些变量，可按下列命令设置一次，再重新激活。

```bash
conda env config vars set -n camcal PYTHONNOUSERSITE=1 PYTHONPATH= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
conda deactivate
conda activate camcal
```

### 仅安装核心命令行功能

如只需要 `mono`、`rig`、`undistort` 和基于普通视频的 EGO 流程，可用单独的精简环境。已安装完整环境时跳过此节。

```bash
conda create -n camcal-core python=3.10 pip
conda env config vars set -n camcal-core PYTHONNOUSERSITE=1 PYTHONPATH= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
conda activate camcal-core
python -m pip install -r requirements.txt
```

需要某一组可选功能时，再用 `python -m pip install -r requirements/gui.txt` 等命令补装。不要在同一环境里叠加其他 OpenCV 包，多个包都会写入 `cv2`。

### 使用 venv 或 uv

如果选择 venv，在未激活 Conda 的终端中运行。Ubuntu 上可用 `python3.10-venv` 提供 venv 组件。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/all.txt
```

使用 uv 的对应命令如下。已有环境可直接激活，跳过创建步骤。

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements/all.txt
```

## 环境与测试

激活选定的 Python 3.10 环境后，在仓库根目录运行。核心流程依赖 [requirements.txt](../requirements.txt)。五面工装沿用 OpenCV 4.5 的偶数行 ChArUco 布局，左上角为带第一个码的白格。更换 OpenCV 版本前应检查字典、方向、板内 ID 和交点坐标。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -t . -v
python -m ego_calibration.simulate_charuco --frames 16
```

第二条 Python 命令运行轻量级图像测试，使用固定的合成四目参数和逐像素射线求交。完整三维仿真请按 [Gazebo 指南](gazebo.md) 运行。

- [通用测试](../tests/test_camcal.py)覆盖混合镜头、间接共视、普通棋盘角点反序、双目图像识别与求解、视频抽帧和旧 JSON。安装 `requirements/gui.txt` 后还会以离屏方式测试单目窗口，无需连接相机。
- 测试在临时目录中生成视频、时间戳、角点和候选参数，完成后自动清理。
- 已设置 `EGO_SCRIPTS` 时额外测试外部 AprilTag 检测器，需要匹配的 Python 扩展及 PyGObject / Rsvg。安装 Fortress 示例世界后才运行对应的 SDF 生成测试。
- [GitHub Actions](../.github/workflows/tests.yml) 在 Ubuntu 上运行离线测试和打印板回读校验。完整 Gazebo 采集、设备录制和桌面显示需要另外验证。

## 检查或重新生成图纸

仓库已有可直接使用的 [PDF](../boards/EGO-4B_ChArUco_420mm_A2.pdf)。修改生成器后再重新生成。Linux 下需安装 Poppler 和 Noto CJK 字体。默认环境已包含制图 Python 依赖。

```bash
sudo apt-get install poppler-utils fonts-noto-cjk
# 仅精简环境需要补装
# python -m pip install -r requirements/print.txt
python calibrate.py print --check
python calibrate.py print
```

`--check` 只读取已发布 PDF。无参数模式重新生成五页 PDF 和编号图，检查 250 个全局码、405 个交点，以及裁切后的识别和交点位置。若图纸改变，同步复核 [工装尺寸图](../boards/fixture_charuco_420.svg)。

## 代码入口

| 工作 | 模块 |
| --- | --- |
| 通用命令、单目界面和设备 | [calibrate.py](../calibrate.py)、[gui.py](../camcal/gui.py)、[camera_devices.py](../camcal/camera_devices.py) |
| 五面工装与交点筛选 | [charuco_five.yaml](../boards/charuco_five.yaml)、[fixture.py](../camcal/fixture.py) |
| 图像、视频、单板和普通棋盘 | [observations.py](../camcal/observations.py)、[targets.py](../camcal/targets.py) |
| 共用投影、位姿、共视和优化 | [geometry.py](../camcal/geometry.py)、[bundle.py](../camcal/bundle.py)、[ceres_backend.py](../camcal/ceres_backend.py) |
| 通用单目、多目和矫正 | [intrinsics.py](../camcal/intrinsics.py)、[rig.py](../camcal/rig.py)、[rectify.py](../camcal/rectify.py) |
| EGO 四路录像和标定附件 | [recording.py](../ego_calibration/recording.py)、[mcap_reader.py](../ego_calibration/mcap_reader.py)、[camera.py](../ego_calibration/camera.py) |
| EGO 提取、初值、先验和评估 | [capture.py](../ego_calibration/capture.py)、[solve.py](../ego_calibration/solve.py)、[evaluate.py](../ego_calibration/evaluate.py) |
| 场景、传感器和运行控制 | [scene.py](../gazebo/scene.py)、[ego_kb4.cc](../gazebo/ego_kb4.cc)、[run_gazebo.py](../run_gazebo.py) |

接入新相机时，可直接导出同步图片或视频，也可把设备数据转换为 [View](../camcal/observations.py)。每条观测包含帧名、板号、板内三维坐标（米）和二维像素。时间和板号一起决定是否共享位姿。参考相机固定为单位变换。普通相机不依赖 EGO 的附件、四路命名或厂商初值。

五面单目和多目默认使用 Ceres。设 `CAMCAL_SOLVER=scipy` 可使用 SciPy 后端。EGO 兼容原有的 `EGO_SOLVER`，设置时优先于通用选项。[五面工装回归测试](../tests/test_fixture.py)使用同一组图像分别验证单目、双目和四目，也覆盖针孔镜头只能看到上板的情形。

## 提交前检查

```bash
git status --short
git diff --cached --stat
git diff --cached --check
git ls-files --stage
```

- `runs/`、`recordings/`、`output/`、`local/`、`.deps/`、`third_party/`、`gazebo/local.json` 及生成的 Gazebo 资产均保留在本机。把录制数据、设备 YAML 和本机路径放在忽略目录中。
- 观测 JSON、结果 YAML、日志和截图可能含有序列号、个人目录或实拍内容。提交前逐项核对暂存文件。不要强制添加被忽略的输出。
- README 插图使用公开的通用仿真模型。更新时先用 `bash gazebo/setup.sh --demo` 生成模型，再运行 `python run_gazebo.py`，选用新生成的 `scene.png` 与 `train_views.png`。
