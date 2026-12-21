# CamCal · 单目与多相机标定

**一套五面 ChArUco 工装，给单目、双目、四目和更多相机使用。** 五张板都为 420 × 420 mm，每张板有独立编号。装好工装后，更换相机、选择针孔或 KB4 鱼眼模型即可。支持同一相机组混用两种镜头。

[五面板打印 PDF](boards/EGO-4B_ChArUco_420mm_A2.pdf) · [工装尺寸图](boards/fixture_charuco_420.svg) · [装配与采集](docs/capture.md#五面工装) · [通用标定指南](docs/general.md) · [EGO 录像](docs/capture.md#录制数据) · [Gazebo](docs/gazebo.md)

## 标定架构

```mermaid
flowchart TD
    fixture["五面 ChArUco 标定工装"] --> detect["统一板面识别与角点提取<br/>OpenCV"]
    detect --> core["统一标定与优化核心<br/>默认 Ceres，可选 SciPy"]
    core --> mono["单目"]
    core --> stereo["双目"]
    core --> multi["多目"]
    core --> ego["EGO 四目"]
    mono --> monoOut["内参与畸变"]
    stereo --> stereoOut["内参、畸变与外参"]
    multi --> multiOut["内参、畸变与外参"]
    ego --> egoOut["内参、畸变与外参<br/>留出验证，可选独立验证"]
```

- **单目**只需要在不同姿态下看到一块或多块板，输出内参和畸变。
- **双目与多目**还输出相机之间的外参。相邻相机要在多个同步时刻看到同一块板，可通过中间相机连接整个相机组。
- **板间夹角和距离无需输入**。每个时刻的每块板各自估计位姿。标定仍依赖板内实际尺寸、平整度、图像清晰度和相机同步。

![五面标定工装与四目头环的 Gazebo 示例](docs/images/fixture.png)

## 安装

推荐使用 **Mamba 或 Conda** 创建独立的 `camcal` 环境。已在 Ubuntu 22.04 x86_64、Python 3.10 上验证。以下命令都在仓库根目录运行。

### 首次安装

以下两种方式任选其一。

**Mamba**

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 mamba env create -f environment.yml
```

**Conda**

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 conda env create -f environment.yml
```

[environment.yml](environment.yml) 创建 Python 3.10 环境，并通过 pip 安装 [requirements/all.txt](requirements/all.txt) 中的标定、图形界面、屏幕单板显示、MCAP 和制图依赖。命令开头的环境设置可避免安装时误用 ROS 或 `~/.local` 里的 Python 包。请保留项目指定的 OpenCV 4.5.5，五面板依赖它的 ChArUco 布局和检测接口。

### 激活和检查

已经有 `camcal` 环境时直接从这里开始。Miniconda 中用 Mamba 创建的环境也可以用 Conda 激活。

```bash
conda activate camcal
python -m pip check
python calibrate.py --help
```

首次检查成功后，每次打开新终端只需激活环境，再运行所需命令。若激活时提示覆盖 `PYTHONPATH`，这是为当前环境隔离 ROS 等外部依赖，退出后会恢复原值。要退出环境，运行 `conda deactivate`。已初始化 Mamba 的终端也可以使用 `mamba activate camcal` 和 `mamba deactivate`。

- 更新依赖、仅安装命令行版本、使用 venv 或 uv，见[环境维护](docs/development.md#环境维护)。
- Gazebo Fortress 与 C++ 插件依赖见[仿真环境](docs/gazebo.md#环境)。MCAP 解码需要 [FFmpeg](docs/capture.md#mcap-输入)。检查或重新生成 PDF 需要 [Poppler 和字体](docs/development.md#检查或重新生成图纸)。

## 选择入口

| 手上的数据或设备 | 子命令 | 结果 |
| --- | --- | --- |
| USB 相机，可通过 OpenCV 读取 | [gui](docs/general.md#实时采集) | 单目拍照、参数、实时矫正与对比图 |
| 一路视频或一组照片 | [mono](docs/general.md#单目标定) | 内参、畸变、逐次误差与覆盖率 |
| 双目、四目或更多同步相机 | [rig](docs/general.md#双目与多目) | 各路内参和相对参考相机的外参 |
| 已有内参 JSON | [undistort](docs/general.md#去畸变) | 矫正图像与新投影内参 |
| EGOViewer 会话或指定格式的 MCAP | [ego](docs/capture.md) | 候选 YAML、留出验证及可选的独立验证 |
| 五面工装或显示器 | [print / screen](docs/capture.md#五面工装) | 检查打印图纸或全屏显示一块平面板 |
| 仅有电脑 | [gazebo](docs/gazebo.md) | 四目仿真、回放与真值对比 |
| 已有 AprilGrid 或 Kalibr 数据 | [兼容流程](docs/aprilgrid.md) | 适用于原四目数据的分步工具 |

## 快速开始

激活 `camcal` 后在仓库根目录运行。把输入替换为自己的数据，`--out` 使用新目录。以下命令都默认使用五面工装，无需指定 `--board`。

```bash
# 单目实时采集和矫正，建议每台相机一个工作目录
python calibrate.py gui --workspace runs/gui/cam01

# 单目鱼眼，一段视频
python calibrate.py mono recordings/lens.mp4 --model fisheye --preview --out runs/lens01

# 单目针孔，一个照片目录
python calibrate.py mono recordings/photos --model pinhole --out runs/lens02

# 双目，每路一个子目录，例如 pair/left 和 pair/right，同名照片代表同一时刻
python calibrate.py rig recordings/pair --model pinhole --reference left --out runs/pair01

# 多目，每路一个同步视频，front 使用针孔模型，其余镜头指定为鱼眼
python calibrate.py rig recordings/videos --aligned --model fisheye \
  --lens front=pinhole --reference front --out runs/rig01
```

`--aligned` 只适用于已确认同编号帧同步的视频。若存在丢帧或启动时间差，请按时间戳匹配并导出同名图片。屏幕单板、旧单板和普通棋盘的尺寸与五面板不同。

| 已有标定板 | 如何选择 |
| --- | --- |
| 五面工装，40 mm 方格、32 mm 码 | 默认，等效于 `--board five` |
| 原单块 ChArUco，14 × 9 格、20 / 15 mm | 加 `--board charuco`，支持[自定义尺寸](docs/general.md#标定板) |
| 传统棋盘格，11 × 8 内角点、格长 10 mm | 加 `--board chessboard` |
| EGO 拍摄屏幕单板 | `ego` 加 `--screen-mm` 和[两轴实测尺寸](docs/capture.md#屏幕单板) |

通用多目默认联合优化各路内参、畸变、相机间外参和各板位姿。可用 `--fix-intrinsics` 固定单目初值。最终内参写入各路的 `intrinsics.json`，相机组结果写入 `rig.json`，平移单位为**米**。EGO 的 `candidate.yaml` 沿用**毫米**。[查看结果字段与验证方法](docs/general.md#结果判读)。

## EGO 录像和 Gazebo

EGO 适配器负责读取出厂参数、同步四路视频和划分验证集。与通用相机共用五面检测器、KB4 投影和联合优化器。

### 使用实机录像

传入完整会话目录，每段包含元数据、标定附件、四路视频和时间戳。只给第一段也能求解并留出部分帧验证。建议另录第二段换轨迹独立验算。

```bash
python calibrate.py ego recordings/train recordings/check --out runs/real_01
```

查看 `cal/report.json` 的覆盖率和警告，以及 `comparison.json` 的独立验证结果。候选参数在 `cal/candidate.yaml`。详见[求解原理与判读](docs/method.md)。原命令 `python calibrate_charuco.py` 仍然可用。程序不会回写设备。

### 运行五面仿真

先按 [Gazebo 环境说明](docs/gazebo.md#环境) 安装系统依赖。公开演示使用通用四目模型和合成参数，无需头环、厂商网格或录像。

```bash
bash gazebo/setup.sh --demo
python calibrate.py gazebo
```

仿真会自动采集两条轨迹，生成 `runs/gazebo_*/README.md`、检测回放和误差报告。查看交互式场景可单独运行 `bash gazebo/launch.sh`。

![四路仿真图像中的 ChArUco 检测交点](docs/images/detections.png)

公开演示的一次复测中，第一段 29 组拟合、7 组留出，第二段 20 组独立验证。各路独立验证的重投影 RMS 为 **0.232–0.339 px**。[逐路结果与限制](docs/gazebo.md#示例结果) 中说明了测试条件。头环实机精度尚待实拍标定板验收。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [environment.yml](environment.yml) 和 [requirements/](requirements/) | Conda / Mamba 环境与 Python 依赖 |
| [calibrate.py](calibrate.py) 和 [camcal/](camcal/) | 命令、单目界面、图像和视频读取、求解与去畸变 |
| [fixture.py](camcal/fixture.py) 和 [geometry.py](camcal/geometry.py) | 共用五面板识别、板内交点坐标、镜头投影和位姿估计 |
| [bundle.py](camcal/bundle.py) 和 [ceres_backend.py](camcal/ceres_backend.py) | 单目与多目共用的 Ceres / SciPy 优化器 |
| [boards/](boards/) | A2 打印文件、板型配置、编号图和工装示意图 |
| [ego_calibration/](ego_calibration/) | EGO 会话读取、时间同步、出厂参数、候选 YAML 和独立验证 |
| [gazebo/](gazebo/) | 场景生成器、C++ 鱼眼传感器插件、构建与启动脚本 |
| [tests/](tests/) | 核心算法、整段视频、屏幕尺度和仿真资产测试 |
| [docs/](docs/) | 实机采集、仿真、算法、兼容与开发指南 |

仓库仅保留可复现代码、定版图纸和公开演示图片。提交前请阅读[开发与数据管理](docs/development.md)及[第三方来源](THIRD_PARTY.md)。
