# EGO 实机采集与标定

[返回首页](../README.md) · [其他相机](general.md) · [结果判读](method.md) · [仿真流程](gazebo.md)

下方工装适用于单目、双目和多目。本文的 EGO 专用流程需要真实头环录像，默认使用五面工装。没有工装时可以拍摄平面屏幕，程序按实测的棋盘尺寸计算平移尺度。

## 五面工装

下载 [A2 五页 PDF](../boards/EGO-4B_ChArUco_420mm_A2.pdf)，对照[尺寸图](../boards/fixture_charuco_420.svg)和[板型配置](../boards/charuco_five.yaml)安装。每块板有 10 × 10 格，每格 40 mm，码外边长 32 mm，棋盘 400 × 400 mm，白边每侧 10 mm。成品 420 × 420 mm。

### 为什么格长 40 mm，码长 32 mm

黑格和白格均为 40 × 40 mm。ArUco 放在**白格**中央，32 mm 包含码自身的黑色边框。白格四边各留 4 mm，让检测器能将码的外轮廓与相邻的黑格分开。若码铺满白格，黑框就会与棋盘黑格相连。码过小则会降低远处或斜视时每个编码单元占据的像素数。

40 / 32 mm 沿用 [MultiCal 的 cube_10x10 示例](https://github.com/oliver-batchelor/multical/blob/ed50a19d130ca5daa2ca10364262d2a64cd97ad9/example_boards/cube_10x10.yaml)，80% 是这个工装的设计取值。每个码周围的 4 mm 留白和整块棋盘外侧的 10 mm 白边是两处不同的尺寸。标定时用 40 mm 计算相邻棋盘交点间距，码用于识别板号和定位交点。

![每块板的 ID 范围与左上角编码](../boards/charuco_420.png)

| 页码 | 站在头环处看 | 板号 | DICT_5X5_1000 中的 ID |
| --- | --- | --- | --- |
| 1 | 中 | 0 | 0–49 |
| 2 | 左 | 1 | 50–99 |
| 3 | 右 | 2 | 100–149 |
| 4 | 上 | 3 | 150–199 |
| 5 | 下 | 4 | 200–249 |

1. 先试印一页，使用实际尺寸 100%，关闭适应纸张和自动缩放。核对 100 mm 标尺及棋盘横、纵两边各 400 mm。打印机左右不可打印区域需小于 10 mm，必要时改用更大的纸张按原尺寸打印。
2. 保留 A2 纸的 420 mm 宽度，上下各裁去 87 mm。把五个不同图案分别贴到平整、哑光的刚性基板上。不要将同一页复印五份。
3. 初次试装可让四翼朝头环内折约 65°，与中板内缘间隔约 10 mm，前双目中点离中板约 400 mm。按实际清晰度、共视和运动空间调整。求解时无须输入这些安装值。

## 屏幕单板

这个入口只显示中板的 50 个码。屏幕上显示立体工装的透视图仍只有一个物理平面。用平面显示器、原生分辨率和 100% 缩放，开始后不要调整窗口尺寸。

```bash
# 仅精简环境需要补装
# python -m pip install -r requirements/screen.txt
python calibrate.py screen --list
python calibrate.py screen --screen HDMI-0
```

将 `HDMI-0` 换成实际输出名称，按 Esc 关闭。默认棋盘为 1200 × 1200 像素。较小的显示器可加 `--side 950`。也可以用 `python calibrate.py screen --png screen.png` 导出 2560 × 1440 的图案。

用尺量取棋盘横向和纵向各十格的总长，排除白边和屏幕边框。两个值都用毫米表示。两轴相差超过 2% 时先检查缩放和测量。屏幕尺寸填错会使平移尺度出错，即使重投影误差很小。

## 录制数据

第一段用于标定与留出验证。第二段可选，用于独立验证。

- 在 EGOViewer 中选择电脑录制及四路原始鱼眼。建议 MP4 媒体模式，切片时长设得比整段录制长。MP4 读取器跟随元数据所指的文件，多分片录制应先确认四路都指向完整的目标片段。
- 保持同一台头环、同样的分辨率和裁切。固定标定板，缓慢移动整个头环，依次改变距离、上下左右位置和俯仰、偏航、滚转角度。第一段约 45–60 秒，尽量获得 40–80 个不同视角，在部分位置停稳。第二段换一条轨迹独立验证。
- 让相邻镜头多次在同一时间看到同一块板。可依次覆盖左侧与前左、前左与前右、前右与右侧。让交点经过画面边缘，特别留意侧向镜头。屏幕单板需要更大范围的移动，留意反光、条纹和摩尔纹。
- 保留完整会话目录，包括唯一的 `meta_*.json`、相机 YAML、四路视频和各自的 `_pts.csv`。传入会话根目录，避免只传 `part0001` 或单个视频。

### MCAP 输入

系统需有 FFmpeg。完整的 `camcal` 环境已包含 MCAP 的 Python 解码依赖。

```bash
sudo apt-get install ffmpeg
# 仅精简环境需要补装
# python -m pip install -r requirements/mcap.txt
```

EGOViewer MCAP 会话请传入有元数据与标定附件的完整目录。独立 MCAP 仅支持具有 `calib_result_cam.yaml` 附件、可识别的 `/camera/head/…/video` 或 `/camera/ego/…/h264` 主题以及相应元数据的录制。具体校验见 [MCAP 读取器](../ego_calibration/mcap_reader.py)。解封装会使用临时磁盘空间，处理长视频前检查可用容量。

## 求解

下例中 `recordings/train` 和 `recordings/check` 是两段不同的会话。每次运行选一个新的输出目录。

```bash
# 只有一段时
python calibrate.py ego recordings/train --out runs/real_single

# 另有一段独立验证时
python calibrate.py ego recordings/train recordings/check --out runs/real_01

# 屏幕单板，按提示输入两项实测值
read -r -p '棋盘宽和高，单位毫米，用空格分隔 ' width height
python calibrate.py ego recordings/train recordings/check \
  --screen-mm "$width" "$height" --out runs/screen_01
```

默认每段等间隔抽取最多 120 组，丢弃缺路或相对 cam_0 超过 1000 微秒的观测。可调 `--limit` 和 `--sync-us`。省略第二段只会进行第一段内的留出验证。

输出包含敏感的设备和路径信息，默认保存在 Git 忽略的 `runs/` 中。验收建议见[结果判读](method.md#检查结果)。
