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

**所有相机默认使用同一套五面工装。** 不需要一次拍全五块。针孔镜头视场较窄，可以只使用能看清的板面。多目需要同一时刻的同板共视，不同镜头可看到同一板面上的不同交点。每路都只看到不同的板时，无法从独立板位姿中确定相机之间的外参。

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
# 五面工装，视频全段均匀抽取最多 80 帧，保存交点图便于检查
python calibrate.py mono recordings/usb01.mp4 --model fisheye \
  --preview --out runs/usb01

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

图片目录读取当前层的 JPG、PNG、BMP 或 TIFF，按名称排序。视频可用 `--limit 40` 均匀选取 40 帧，或用 `--step 15 --limit 80` 从第 0 帧起每隔 15 帧取一帧，最多取 80 帧。默认按各次板面重投影 RMS 的中位数和中位绝对偏差筛掉明显离群观测，至多剔除 20%。可用 `--no-reject` 对照。

## 双目与多目

图像输入按相机名建立子目录。只在同名、同板的观测间建立外参约束，后缀可以不同。同一路目录中不可有相同主文件名。允许个别照片缺失，不能把剩余照片按顺序重新编号。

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

视频目录直接放各路文件，文件主名作为相机名。`--aligned` 表示已经确认各路同编号帧的采集时刻一致。程序会检查帧率和总帧数，仅凭这两项无法证明硬件同步。若存在启动延迟或丢帧，请按时间戳匹配并导出同名图片。带原始时间戳的 EGO 会话优先用 [ego](capture.md#求解)。

`--model` 设置默认镜头模型，可重复传入 `--lens 相机名=模型`。未指定 `--reference` 时按名称排序取第一台。每对用于连接相机组的相机至少需要 3 个不同时间的同板观测，建议拍摄更多不同姿态。允许经中间相机间接连接。普通棋盘有朝向歧义，程序会比较对称方向下的位姿一致性。视点变化小时优先选有编号的 ChArUco。

## 结果判读

- `mono` 输出 `intrinsics.json`，`rig` 为每台相机输出 `相机名/intrinsics.json`。检查 `image_size`、`K`、`D`、`warnings`、`skipped_images` 和 `outlier_images`。焦距与主点单位为像素，板内长度与位姿平移单位为米。`used_images` 和 `face_ids` 成对记录观测，一帧可出现多次。
- 五面模式的 `panel_frames` 分别统计中、左、右、上、下板的有效帧数。某个板面为零可以正常标定。`recovered_poses` 记录改用鱼眼光线反投影重新定位的帧和板号。可用 `--preview` 核对各板交点。
- `rig` 先估计每个镜头的初值，再用同一套优化器联合求解内参、畸变、相机间外参和每一时刻各块板的独立位姿。单路独自看到的板只约束该路的内参。加 `--fix-intrinsics` 可固定本次各路独立求得的内参。
- 每路 `intrinsics.json` 的 `stage` 为 `rig` 时，K 和 D 与 `rig.json` 中该路最终值一致。`mono_rms_px` 是联合优化前的单目拟合误差，每路文件中的 `rms` 由最终参数和该路所有保留观测计算。`rig.json` 的 RMS 和 P95 仅统计共视观测，`shared_timestamps` 按相机对统计独立时间数。同一时刻的多块板只计一次。
- 采用光学坐标系，x 向右、y 向下、z 向前。`T_cam_from_ref` 为 4 × 4 矩阵，满足 `X_cam = R @ X_ref + t`，平移 t 单位为米。相机光心在参考系中的位置是 `-R.T @ t`。参考相机的变换为单位阵。
- `rms` 或 `rms_px` 与 `p95_px` 是参与拟合的交点误差，单位为像素。`hull_fraction` 是交点凸包占画面的比例。若交点集中在画面中央，即使误差小也应补拍四周。使用另一段数据复测，检查参数稳定性和实际基线长度。通用模式未自动进行独立验证。

## 去畸变

```bash
python calibrate.py undistort recordings/photo.png \
  --intrinsics runs/usb01/intrinsics.json --out runs/corrected
```

支持单张图、图像目录或视频。视频默认逐帧输出 PNG，长视频可加 `--step 30 --limit 10` 先检查少量帧。旧单目项目里带 `model`、`K`、`D` 和 `image_size` 的 JSON 可直接使用。原始分辨率要与标定一致。`--balance` 在 0 到 1 之间调节视场。矫正目录里的 `intrinsics.json` 对应新透视图像，畸变系数为零。该命令按单个镜头矫正，不做双目极线对齐。
