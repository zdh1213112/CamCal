# AprilGrid 与 Kalibr 兼容流程

[返回首页](../README.md) · [五面 ChArUco 主流程](capture.md)

保留这条路径用于已有 AprilGrid 数据和独立对照。两种板的字典、角点顺序和尺寸不同，不能混用。五面 ChArUco 无需安装外部 AprilTag 扩展。

## AprilGrid

[板型配置](../boards/aprilgrid.yaml)使用 tag36h11，每面 6 × 6 个标签，黑框边长 60 mm，间隔 20 mm。A1 图纸裁切后为 520 × 520 mm。生成图纸时需安装 `requirements/print.txt` 中的依赖。

```bash
python -m ego_calibration.print_aprilgrid
python -m ego_calibration.capture --target aprilgrid --boards 5 --out runs/svg
```

第一条生成 `output/pdf/EGO-4B_A1.pdf`，第二条生成连续编号的五张 SVG。每块板使用 36 个码，第一块从 0 开始。

实拍检测使用带 `scripts/ego_detector.py` 和已编译 Python 扩展的 [ego-apriltag](https://github.com/zdh1213112/ego-apriltag)。Python 扩展需使用当前 Python 3.12 和 NumPy 2 重新编译，旧版 CPython 3.10 的二进制扩展无法直接导入。设置 `EGO_SCRIPTS` 为该项目的 scripts 目录。CPU 为默认，外部 CUDA 后端已编译时可给提取命令加 `--device cuda`。

```bash
export EGO_SCRIPTS=/path/to/ego-apriltag/scripts
python -m ego_calibration.capture recordings/train --target aprilgrid --boards 5 --out runs/april_train
python -m ego_calibration.solve runs/april_train/observations.json --out runs/april_cal
python -m ego_calibration.capture recordings/check --target aprilgrid --boards 5 --out runs/april_check
python -m ego_calibration.evaluate runs/april_check/observations.json runs/april_cal/candidate.yaml --out runs/april_eval
```

使用单块板时将两处板数都改为 1。低层提取入口默认选择五面 ChArUco。已有 AprilGrid 数据和生成 SVG 的命令请显式指定 `--target aprilgrid`。

## Kalibr 对照

单块 AprilGrid 可导出 ROS1 bag。需要 `rosbags==0.9.23` 和 `ruamel.yaml==0.18.6`。将 bag 和板型配置交给独立安装的 Kalibr 环境，按真实共视关系设置相机顺序。下例按左侧、前左、前右、右侧排列。

```bash
python -m ego_calibration.capture recordings/train --target aprilgrid --boards 1 --bag --out runs/bag
kalibr_calibrate_cameras --bag runs/bag/ego.bag --target boards/aprilgrid.yaml \
  --models pinhole-equi pinhole-equi pinhole-equi pinhole-equi \
  --topics /cam3/image_raw /cam0/image_raw /cam1/image_raw /cam2/image_raw
python -m ego_calibration.evaluate runs/april_check/observations.json /path/to/camchain.yaml --out runs/kalibr_eval
```

评估器根据 topic 顺序把 Kalibr 的变换链换算到 cam_0。测试覆盖链式坐标转换，未完成真实头环和 Kalibr 的整套对照实验。

## 其他实验选项

- 多板默认每个时刻独立估计各板位姿。明确需要刚性靶架时，给求解命令加 `--learn-rig`，输出 `rig.json`。以相同靶架重用时，给求解和多板验证命令传入 `--rig /path/to/rig.json`。安装改变后应重新估计。
- 实验性单帧模式用 `--start 60 --limit 1` 提取一组，求解加 `--station`。每路要有至少两个朝向差异足够大的板面，且覆盖率至少 35%。单帧没有留出组，务必另录不同视角验证。
