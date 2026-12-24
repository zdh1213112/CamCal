# 通用相机标定

[返回首页](../README.md) · [EGO 四目](capture.md) · [开发和复现](development.md)

先按[安装说明](../README.md#安装)激活虚拟环境。通用入口接受 OpenCV 能读取的原始图像或视频，不需要厂商标定文件。专有 SDK 相机可先导出原始帧，多目要保留同步关系。单目窗口可直接使用 OpenCV 能打开的采集设备。

## 选镜头和拍摄方式

| 模型 | 适用镜头 | JSON 中 D 的顺序 |
| --- | --- | --- |
| `fisheye` | 鱼眼，OpenCV fisheye 的 KB4 模型 | k1, k2, k3, k4 |
| `pinhole` | 普通透视镜头，带径向和切向畸变 | k1, k2, p1, p2, k3 |

选择与成像方式相符的模型。请用未经过去畸变、拼接、防抖裁切的原始画面。保持采集模式和焦距不变，每路各用一种分辨率。裁切、变焦或更换镜头后要重新核对内参。全景拼接图、非中心投影、特殊全向模型、深度尺度、相机与 IMU 外参和手眼标定不在这两个模型的范围内。

单目可拍一段 30–60 秒视频或收集数十张清晰照片。让板面出现在画面各边缘与四角，改变距离、俯仰、偏航和滚转。多目保持相机间刚性，移动整个相机组或移动标定板。每路至少需要 5 帧有效观测，连续拍摄同一姿态无法提供足够约束。对高速运动或滚动快门，尽量在各姿态停稳后采样。

## 标定板

**所有相机默认使用同一套五面工装。** 不需要一次拍全五块，可以只看到一块板的一部分。每块独立检查板号和交点，至少 10 个有效棋盘交点，跨至少 3 行和 3 列，且不共线。这是进入位姿估计的最低条件，交点分布越开越好。两块板各有 6 个交点时，两块都无法使用。

多目需要同一时刻的同板共视。左右相机分别看到中板的左半边和右半边时，即使没有重复的交点编号，也可以通过各点在中板上的已知坐标约束外参。若始终是左相机只看左板、右相机只看右板，又没有中间相机建立连接，则只能各自求内参。详见[四目采集示例](capture.md#如何安排四目共视)。

| 参数 | 默认规格 | 识别方式 |
| --- | --- | --- |
| **默认** `--board five` | [五张 420 mm 板](capture.md#五面工装)，每张 10 × 10 格，格长 40 mm，码长 32 mm | 固定旧版布局，ID 0–249 分属五块，可只看到其中几块 |
| `--board charuco` | 14 × 9 **方格**，格长 20 mm，码长 15 mm，DICT_5X5_100 | 单块，左上角布局按新版，允许部分可见 |
| `--board chessboard` | 11 × 8 **内角点**，格长 10 mm | 普通黑白棋盘，需看全内角点 |

`--cols` 和 `--rows` 分别表示制板时的横向和纵向数量。手持旋转时不用互换。单块 ChArUco 还可指定 `--dictionary`、`--marker-mm` 和 `--legacy`。旧版 OpenCV 4.5 生成的偶数行板左上角为带码白格，应带 `--legacy`。单板默认从 ID 0 编号。普通棋盘用 `--square-mm` 指定实际格长。五面模式按定版尺寸处理，不接受尺寸覆盖。

## 实时采集

```bash
python calibrate.py gui --workspace runs/gui/usb01
```

1. 选择设备或输入设备路径，检查实际输出分辨率和镜头模型。界面默认选择五面工装并锁定板型尺寸。需要使用旧照片时，切换到对应的单板或棋盘格。每台相机单独指定工作目录，避免同分辨率设备混用照片。
2. 打开相机，用空格保存清晰的板面照片。改变视角后再拍下一张。五面模式会标出检测到的板号和方向。点“开始计算标定参数”，检查错误提示、覆盖和检测图。
3. 点“加载已有参数”可选择旧工程的 JSON 或命令行导出的单路内参。打开实时矫正，观察直线，按需保存对比图。边缘压缩仅用于显示。
4. 照片位于工作目录的 `data/calibration/images/`，参数在 `data/calibration/camera_intrinsics/`，按实际分辨率区分。再次计算时，已有的同名参数会备份到 `history/`。切换实体板尺寸前用“归档并新建批次”保留上一批照片。

## 单目标定

```bash
# 五面工装，从全段候选中选择最多 80 帧，保存交点图便于检查
python calibrate.py mono recordings/usb01.mp4 --model fisheye \
  --preview --out runs/usb01

# 使用另一段视频复测内参
python calibrate.py mono recordings/train.mp4 --model fisheye \
  --check recordings/check.mp4 --out runs/usb02

# 使用旧项目默认的单块 ChArUco
python calibrate.py mono recordings/old_photos --model fisheye --board charuco --out runs/old

# 自定义单板
python calibrate.py mono recordings/photos --model pinhole --board charuco \
  --cols 8 --rows 6 --square-mm 30 --marker-mm 22 --dictionary DICT_4X4_50 \
  --out runs/custom

# 传统棋盘，横向 11、纵向 8 个内角点
python calibrate.py mono recordings/checker --model fisheye --board chessboard \
  --cols 11 --rows 8 --square-mm 10 --out runs/checker
```

### 选帧与去重

- 图片目录读取当前层的 JPG、PNG、BMP 或 TIFF。默认按文件名排序，指定时间戳后按时间组采样。用 `--step` 和 `--limit` 可限制初始采样范围。
- 视频默认在全段均匀取最多 240 组候选，优先保留清晰、反差足够、补充画面覆盖和视角变化的观测，最多保留 80 组。`--limit 40` 对应最多 120 组候选、40 组入选。多目按整组筛选，优先保留同板共视。加 `--preview` 会为全部候选保存检测图，请预留空间。
- `--uniform --limit 40` 直接均匀抽取最多 40 组。`--step 15 --limit 80` 从第 0 帧起每隔 15 帧取一帧，最多取 80 帧。这两种方式都不会扩充候选。
- 程序比较同一路、同一板面、相同板内坐标的交点在不同时刻的位移。至少 70% 的点在 1 像素或短边的 0.1% 以内（取较大值）时，视作近似重复的板面。整组重复优先保留质量较好的一组。每路需要至少 5 个有效视角，同一帧的五块板不能算作五个视角。去重只筛除近似静止的画面，采集时仍要主动改变姿态。
- 求解时按各次板面重投影 RMS 的中位数和中位绝对偏差筛掉明显离群观测，至多剔除 20%。通用命令的 `--no-reject` 同时关闭逐角点与整板误差筛选，保留检测几何、去重、姿态和共视检查。

### 五面初始化与异常交点

1. 五面鱼眼先使用 OpenCV 常规初始化。数值求解失败时，从画幅和等距投影给出粗略焦距，把各块板的光线转入各自的局部透视平面，先用 PnP 定位可解的板面。首轮仍需至少 5 个不同视角。优化 KB4 后重新定位遗漏的板面，再用完整观测联合优化。无法可靠恢复的板面会给出帧名和板号。
2. 首次初始化进入分阶段求解时，默认检查孤立异常交点。常规初始化成功时沿用原有整板筛选。想为正常求解的五面针孔或鱼眼数据也启用逐点检查，可加 `--filter-corners`，建议同时用 `--baseline` 复测。
3. 程序只复核误差异常的板面。判定阈值取 3 px 与板面中位数加 6 倍稳健标准差两者中的较大值，稳健标准差按 1.4826 倍中位绝对偏差计算。先用 RANSAC 估计板面位姿，再用其余点重新定位，回到原图像素上确认异常。每次保留至少 80% 的点，且仍须满足 10 个交点、3 行、3 列和不共线的条件。筛掉交点后从头求解。该步骤不改变原图或检测文件。

在 `intrinsics.json` 中，`initialization.method` 为 `opencv` 或 `staged_kb4`。分阶段时 `seed_panels` 和 `panels` 分别是首轮可定位的板面观测数与输入总数。`corner_filter_enabled` 表示本次是否启用逐点检查。`outlier_corners` 逐点列出帧名、板号、板内交点 `corner_id`、原检测数组下标 `point_index`、板内米制坐标、像素、复核误差和阈值。局部可见时下标与交点 ID 可能不同。`outlier_images` 记录整块板面观测的剔除。

## 双目与多目

图像输入按相机名建立子目录。未提供时间戳时，只在同名、同板的观测间建立外参约束，后缀可以不同。同一路目录中不可有相同主文件名。允许个别照片缺失，不能把剩余照片按顺序重新编号。

```text
recordings/rig/
├── left/
│   ├── 0001.png
│   └── 0002.png
└── right/
    ├── 0001.jpg
    └── 0002.jpg
```

```bash
# 左鱼眼、右针孔，左侧为参考系
python calibrate.py rig recordings/rig --model fisheye --lens right=pinhole \
  --reference left --out runs/pair

# 已同步的视频，每台一份，例如 front.mp4、left.mp4 和 right.mp4
python calibrate.py rig recordings/videos --aligned --reference front \
  --model fisheye --limit 50 --out runs/rig
```

视频目录直接放各路文件，文件主名作为相机名。`--aligned` 表示已经确认各路同编号帧的采集时刻一致。程序会检查帧率和总帧数，仅凭这两项无法证明硬件同步。若存在启动延迟或丢帧，优先使用时间戳。带原始时间戳的 EGO 会话优先用 [ego](capture.md#求解)。

`--model` 设置默认镜头模型，可重复传入 `--lens 相机名=模型`。未指定 `--reference` 时按名称排序取第一台。每对用于连接相机组的相机至少需要 3 个不同时间的同板观测，建议拍摄更多不同姿态。允许经中间相机间接连接。普通棋盘有朝向歧义，程序会比较对称方向下的位姿一致性。视点变化小时优先选有编号的 ChArUco。

### 时间戳配对

在同一根目录放置 `left.avi`、`left.csv`、`right.avi`、`right.csv`。视频的 CSV 按实际解码顺序每帧一行，第一行写列名，允许有其他列。使用同一时钟下的原始曝光时间，单位为整数微秒。

```csv
timestamp_us
1700000000000000
1700000000033333
1700000000066666
```

照片输入时，CSV 和各相机文件夹同级。例如 `left.csv` 的 `filename` 列填写 `left/` 目录内的完整文件名。两路照片无需同名。

```csv
filename,timestamp_us
frame_11.png,1700000000000000
frame_15.png,1700000000066666
```

```bash
python calibrate.py rig recordings/train --model fisheye --timestamps \
  --sync-us 1000 --check recordings/check --out runs/timed
```

各路时间戳必须严格递增，记录数与文件相符。`--sync-us` 默认 1000，允许为 0，必须小于任一路最短帧间隔的一半，以避免一个时间窗内出现多个匹配候选。时间组里最早、最晚两路的时间差不能超过该值。每帧只参加一组，允许缺路。单路独占的观测仅约束该路镜头。不会补帧或按缺失数量平移后续帧号。

`--timestamps` 与 `--aligned` 互斥。各路都从零开始的相对时间、按帧号和帧率推算的时间无法反映启动时差。原始时钟不同步时，需要先校齐时钟。

### 独立验证

`--check` 接收另一段独立录制的原始数据，保持设备、镜头、分辨率和相机间刚性关系不变，换一条采集轨迹。多目两组数据必须有相同的相机名，沿用同一配对方式。程序会拒绝重复的输入文件及检测到的相同画面，无法识别所有裁剪、转码或重复录制的内容。

验证时固定所有相机内参、畸变和相机间外参，只重新求每个时刻各板的独立位姿。视频直接均匀抽样，指定 `--step` 时按步长取样。验证不按拟合误差剔除困难画面。多目主指标只统计同帧同板共视，要求至少 3 个不同时刻的共视连接整个相机组。只有标定数据时仍可运行，未提供的验证结果记为 `null`。

### 与已有参数对照

在原命令中加 `--baseline`，传入旧版 CamCal 的输出目录，或直接传入单目的 `intrinsics.json`、多目的 `rig.json`。配合 `--check` 使用。请选同一套设备、同一采集模式，保持镜头模型和分辨率一致。

**单目示例**先保存默认结果，再用同一组录像检查逐交点筛选的影响。两个输出目录分别保留。

```bash
python calibrate.py mono recordings/train.mp4 --model fisheye \
  --check recordings/check.mp4 --out runs/lens_base
python calibrate.py mono recordings/train.mp4 --model fisheye --filter-corners \
  --check recordings/check.mp4 --baseline runs/lens_base --out runs/lens_trial
```

**多目示例**假设已有 `runs/rig_base`。保持相机名称、参考系和安装关系一致。

```bash
python calibrate.py rig recordings/train --timestamps --reference left \
  --model fisheye --check recordings/check --baseline runs/rig_base \
  --filter-corners --out runs/rig_trial
```

新旧两套参数分别固定在同一批验证交点上打分。鱼眼对照使用旧内参定义分区，同一交点始终落在同一组。验证结果不会用于选帧、调参或改写旧文件。未指定 `--baseline` 时仍可单独使用 `--check`。

- 查看 `quality.json → independent_validation → baseline_comparison`。每个指标包含 `baseline`、`candidate` 和 `delta`，差值为本次减旧版，单位为像素。任一相机、任一有数据的鱼眼分区或通用多目整体的 RMS、P95 升高，都会给出 `review`，即使全局平均误差下降。
- 每路的 `parameter_change` 给出焦距、主点的像素变化和畸变系数变化。多目还列出相对旋转角 `rotation_deg`、平移向量之差的模长 `translation_mm` 和相对参考相机的基线长度变化 `baseline_mm`。基线变短时最后一项为负。变化量只能反映两次结果的差异，判断哪一版更准确仍需实测。
- `baseline_comparison.status` 为 `no_regression` 仅表示已比较的指标未升高。若训练集拍到鱼眼外圈，验证集没有覆盖，该分区无法比较，顶层 `status` 仍会是 `review`。两段都没拍到的区域也无法判断精度。若依据复测结果选择了配置，请再换一段独立数据作最终验收。
- 像素误差无法识别所有棋盘格同时印错比例的情况。实机需要核对每张板横纵各十格是否为 400 mm，用已知基线或物体长度核查平移尺度。

## 结果判读

- `mono` 输出 `intrinsics.json`，`rig` 为每台相机输出 `相机名/intrinsics.json`。检查 `image_size`、`K`、`D`、`warnings`、`skipped_images` 和 `outlier_images`。焦距与主点单位为像素，板内长度与位姿平移单位为米。`used_images` 和 `face_ids` 成对记录观测，一帧可出现多次。
- 五面模式的 `panel_frames` 分别统计中、左、右、上、下板的有效帧数。某个板面为零可以正常标定。`recovered_poses` 记录改用鱼眼光线反投影重新定位的帧和板号。可用 `--preview` 核对各板交点。
- `rig` 先估计每个镜头的初值，再用同一套优化器联合求解内参、畸变、相机间外参和每一时刻各块板的独立位姿。单路独自看到的板只约束该路的内参。加 `--fix-intrinsics` 可固定本次各路独立求得的内参。
- 每路 `intrinsics.json` 的 `stage` 为 `rig` 时，K 和 D 与 `rig.json` 中该路最终值一致。`mono_rms_px` 是联合优化前的单目拟合误差，每路文件中的 `rms` 由最终参数和该路所有保留观测计算。`rig.json` 的 RMS 和 P95 仅统计共视观测，`shared_timestamps` 按相机对统计独立时间数。同一时刻的多块板只计一次。
- 采用光学坐标系，x 向右、y 向下、z 向前。`T_cam_from_ref` 为 4 × 4 矩阵，满足 `X_cam = R @ X_ref + t`，平移 t 单位为米。相机光心在参考系中的位置是 `-R.T @ t`。参考相机的变换为单位阵。
- `quality.json` 汇总 `training` 和 `independent_validation`。有警告时 `status` 为 `review`，无警告但没有独立验证时为 `not_checked`，已独立验证且无警告时为 `checked`。这些标记用于初筛，验收时还要测量基线、检查畸变和重复采集的稳定性。
- 鱼眼相机的 `angular_errors.bins` 按实测像素对应光线离光轴的角度分成 0–30°、30–60°、60–85°、≥85°，边界归入较大角度组。每组给出 `corners`、`rms_px` 和 `p95_px`。无观测时误差为 `null`。超出 KB4 首个单调区间的点计入 `unassigned_corners`，仍保留在总体误差中。单路文件统计全部保留点，`rig.json` 和多目独立验证主指标只统计共视点。角度来自拟合模型，像素误差反映重投影的一致性。
- `coverage_grid_4x4` 按从上到下、从左到右统计各区有交点的帧数。同一帧多个板落在同一区只计一次。`hull_fraction` 是交点凸包占画面的比例。若交点集中在画面中央，即使误差小也应补拍四周。结合实际有效成像区域判断鱼眼暗角。
- `selection` 记录候选中的有效帧、重复帧、因上限未入选的帧和选中数量。`image_quality` 在检测到的板面范围内估计清晰度与亮度分位数。`low_sharpness` 和 `poor_exposure` 列出建议检查的候选帧。
- `rig.json` 的 `synchronization` 记录配对方式。时间戳模式还记录各路缺失组数、时间差 P95 和最大值、每个候选时间组的原始帧名和时间戳。缺失组指该时刻没有匹配帧，可能由启动时间、帧率或丢帧造成。先核对同步再查看以像素为单位的 RMS 与 P95，匀速运动时固定的时间偏差可能表现为错误的基线长度。

## 去畸变

```bash
python calibrate.py undistort recordings/photo.png \
  --intrinsics runs/usb01/intrinsics.json --out runs/corrected
```

支持单张图、图像目录或视频。视频默认逐帧输出 PNG，长视频可加 `--step 30 --limit 10` 先检查少量帧。旧单目项目里带 `model`、`K`、`D` 和 `image_size` 的 JSON 可直接使用。原始分辨率要与标定一致。`--balance` 在 0 到 1 之间调节视场。矫正目录里的 `intrinsics.json` 对应新透视图像，畸变系数为零。该命令按单个镜头矫正，不做双目极线对齐。
