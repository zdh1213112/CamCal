# 开发、复现和数据管理

[返回首页](../README.md) · [算法说明](method.md) · [第三方来源](../THIRD_PARTY.md)

## 环境维护

首次使用请按[安装说明](../README.md#安装)创建 `camcal`。默认环境通过 [environment.yml](../environment.yml) 复用 [requirements/all.txt](../requirements/all.txt)，它包含核心依赖和图形界面、MCAP、打印三组可选依赖。调整 Python 包版本时修改对应的 requirements 文件。

### 版本迁移

- 主环境是 Python 3.12、`opencv-python==4.12.0.88`、NumPy 2.2.6、SciPy 1.15.3 和 pyceres 2.6。单目窗口和全屏显示共用 PySide6。请在空环境中安装，避免同时加载不同来源的 OpenCV 或 Qt 插件。
- 先用 `conda run -n camcal python --version` 确认已有环境的版本。若是 Python 3.10，请先退出该环境。需要保留旧版时可执行 `conda rename -n camcal camcal-legacy` 腾出名称，确认不再需要旧版时也可执行 `conda env remove -n camcal`。再按[首次安装](../README.md#首次安装)创建新版 `camcal`。下方的更新命令仅适用于已有的 Python 3.12 环境。
- 五面工装固定使用 `setLegacyPattern(True)`。打印的 250 个全局码和五面板的交点编号保持不变。新版检测器输出的交点 0 位于左上方，保存到五面或屏幕观测文件前按行翻转编号，保留旧版左下方为 0 的约定。图像像素和三维坐标轴都无需翻转。普通单板直接使用其板对象提供的交点坐标。
- 在新环境执行 `python calibrate.py print --check` 可回读已发布 PDF，检查五页各 50 个码和 81 个棋盘交点。无需重新生成图纸。旧版四目观测文件可直接交给 `python -m ego_calibration.solve`，已中断的 Gazebo 采集请用原环境和原代码续跑。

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
conda create -n camcal-core python=3.12 pip
conda env config vars set -n camcal-core PYTHONNOUSERSITE=1 PYTHONPATH= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
conda activate camcal-core
python -m pip install -r requirements.txt
```

需要某一组可选功能时，再用 `python -m pip install -r requirements/gui.txt` 等命令补装。不要在同一环境里叠加其他 OpenCV 包，多个包都会写入 `cv2`。

### 使用 venv 或 uv

如果选择 venv，在未激活 Conda 的终端中运行。Ubuntu 上可用 `python3.12-venv` 提供 venv 组件。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/all.txt
```

使用 uv 的对应命令如下。已有环境可直接激活，跳过创建步骤。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements/all.txt
```

## 环境与测试

激活 Python 3.12 环境后，在仓库根目录运行。核心流程依赖 [requirements.txt](../requirements.txt)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -t . -v
python -m ego_calibration.simulate_charuco --frames 16
```

第二条 Python 命令运行轻量级图像测试，使用固定的合成四目参数和逐像素射线求交。完整三维仿真请按 [Gazebo 指南](gazebo.md) 运行。

- [通用测试](../tests/test_camcal.py)覆盖混合镜头、间接共视、普通棋盘角点反序、双目图像识别与求解、视频抽帧和旧 JSON。安装 `requirements/gui.txt` 后还会以离屏方式测试单目窗口，无需连接相机。
- [采集与验证测试](../tests/test_reliability.py)生成两路只看到同一板不同半边的图像，核对 100 mm 基线、独立验证和故意偏移外参后的误差，同时覆盖时间戳错位、丢帧、重复画面及多目整组选帧。单独运行 `python -m unittest tests.test_reliability -v`。
- [五面精度测试](../tests/test_five_accuracy.py)覆盖 Ceres 和 SciPy 分阶段初始化、异常交点与板面保留、独立验证不删点、角度边界、非单调 KB4，以及焦距、外参或某一分区退化的基准对照。可运行 `python -m unittest tests.test_five_accuracy -v`。
- 测试在临时目录中生成视频、时间戳、角点和候选参数，完成后自动清理。
- 已设置 `EGO_SCRIPTS` 时额外测试外部 AprilTag 检测器，需要使用 Python 3.12、NumPy 2 编译的扩展和 PySide6 的 QtSvg。安装 Fortress 示例世界后才运行对应的 SDF 生成测试。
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
| 五面工装与交点筛选 | [charuco_five.yaml](../boards/charuco_five.yaml)、[fixture.py](../camcal/fixture.py)、[corners.py](../camcal/corners.py) |
| 鱼眼分区与新旧参数对照 | [angular.py](../camcal/angular.py)、[precision.py](../camcal/precision.py) |
| 图像、视频、单板和普通棋盘 | [observations.py](../camcal/observations.py)、[targets.py](../camcal/targets.py) |
| 通用时间戳匹配、同步选帧、独立验证和质量报告 | [timing.py](../camcal/timing.py)、[selection.py](../camcal/selection.py)、[validation.py](../camcal/validation.py) |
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
