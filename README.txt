SAM3D 原始几何重建
==================

入口是项目根目录下的 python3 pipeline.py <阶段> <参数>。流程包括 HDF5 检查、
按语义识别目标、SAM2 点选和传播、固定相机标定、SAM3D 生成和多视角回投。

SAM3D 每个候选使用单个固定视角的一张 RGB 图和一张物体 mask，MoGe 提供
内部 pointmap。多视角轮廓和可用的原始双目深度用于拟合旋转、平移和一个
统一尺度。导出的 GLB 保留 SAM3D 的网格形状、面连接和颜色。

一、运行环境
------------

准备 Linux、CUDA GPU 和两个 Python 3.11 环境。默认使用 .venv 运行数据处理
和 SAM2，使用 .venv-sam3d 运行 SAM3D、刚体拟合和回投。已有环境可通过
--python-data 和 --python-mesh 指定。通过 --gpu 选择 CUDA 设备，
CUDA_HOME 可指向本机的 CUDA toolkit。公共参数放在阶段名前。

从各项目的源码检出下列版本到 third_party 下相应目录。
- sam2（facebookresearch/sam2）2b90b9f5ceec907a1c18123530e92e794ad901a4
- sam-3d-objects（facebookresearch/sam-3d-objects）f91db411c50efee93d8db7aeb323885650f6f722
- MoGe（microsoft/MoGe）a8c37341bc0325ca99b9d57981cc3bb2bd3e255b
- pytorch3d（facebookresearch/pytorch3d）75ebeeaea0908c5527e7b1e305fbc7681382db47

requirements.lock.txt 和 requirements.sam3d.lock.txt 记录使用过的依赖版本。
SAM2 环境用 PyTorch 2.7.1 / CUDA 12.8，SAM3D 环境用 PyTorch 2.5.1 /
CUDA 12.1。先从 PyTorch 对应的 CUDA 索引安装 torch 和 torchvision，再从
项目根目录安装各自的依赖清单。在 SAM3D 环境中用
pip install --no-build-isolation ./third_party/pytorch3d
按本机 PyTorch 和 CUDA 编译 PyTorch3D。CUDA 扩展还需要匹配的 CUDA
toolkit 和编译器。模型推理需要以下本地权重。

  checkpoints/sam2.1_hiera_large.pt
  checkpoints/moge-vitl/model.pt
  checkpoints/modelscope-cache/models/facebook--sam-3d-objects/snapshots/master/checkpoints/

SAM3D 权重目录需包含 pipeline.yaml 及其引用的检查点。深度恢复阶段额外需要
DataAudit，可在数据环境中安装，或通过 --recovery-source 指向其 src 目录。

二、提取目标和视频
------------------

以下以 example 为输出目录名。根据输入片段和相机时间戳选择实际帧号。

  python3 pipeline.py inspect raw-data/example.hdf5 --output outputs/example
  python3 pipeline.py targets raw-data/example.hdf5 --output outputs/example/targets.json

targets 根据 dataset/meta 的结构化语义分配 object_id，保留每个物体的角色。
在 targets.json 的各物体 streams 下添加点选，坐标为原图像素。也可以填写
与原图同尺寸的 mask_path。相对 mask 路径以提示 JSON 所在目录为基准。

  "RGBD_0_color": [{"frame_index":30,"points":[[640,435],[620,490]],"labels":[1,0]}]

使用 parts 可分别点选同一物体的不同部件，再合并 mask。每个物体可在不同视角
分别初始化。固定相机为 RGBD_0_color、RGBD_1_color、RGB_Camera0/1/2。

三、检查 mask 并传播
---------------------

  python3 pipeline.py --gpu 0 seeds --episode outputs/example \
    --prompts outputs/example/targets.json --output outputs/example/seeds

检查 seeds/overview.jpg，确认目标和遮挡边界。seeds/tracking_prompts.json
包含后续可直接使用的 mask 路径。某视角的目标不可见时可省略该视角的提示。

  python3 pipeline.py --gpu 0 track --episode outputs/example \
    --prompts outputs/example/seeds/tracking_prompts.json --output outputs/example/masks \
    --count 43

--start / --count 可设置静止窗口或按需扩大传播范围。拟合帧、验证帧及各相机
对应的种子帧须落在所需窗口内，mask 文件名沿用各相机的原始帧号。重新调整
跟踪提示或窗口时使用新的跟踪输出目录。

四、固定相机标定和原始深度
--------------------------

  python3 pipeline.py calibrate outputs/example --frames 30 42
  python3 pipeline.py depth --episode outputs/example --source raw-data/example.hdf5 \
    --output outputs/example/depth --cameras RGBD_0 --frames 30 42 \
    --recovery-source /path/to/DataAudit/src

RGBD 的彩色帧及左右目按时间戳配对。选择两路 RGBD 时按各自同步后的彩色帧号
填写 --frames。可用 --reuse-calibration 指定同一 episode 的既有深度目录。
深度保持原始双目估计，误差仅在有效重叠像素上统计。标定未验收的相机仍可在
外参可用时提供 RGB 轮廓。

五、重建
--------

将 configs/reconstruct.example.json 复制为自己的配置，填写标定和跟踪的路径。
普通相对路径以配置文件所在目录为基准，depth_roots 以 episode 目录为基准。

  python3 pipeline.py reconstruct configs/reconstruct.example.json --plan
  python3 pipeline.py --gpu 0 reconstruct configs/reconstruct.example.json

--plan 检查语义目标、输入 mask、时间匹配和深度路径。重建输出目录须为新目录。
fit_cameras 指定两路有目标 mask 的固定相机，fit_frame 是 RGBD_0 的原始帧号。
validation_frames 使用同一位姿回投，应选物体保持静止的帧，并设置
static_validation 为 true。

candidate_cameras 可指定一个清晰的固定视角。若配置多个视角，每个视角单独
生成一个候选，按拟合相机的轮廓和可用深度选型。每个视角默认取最早的已检查
mask。用 candidate_frame 指定该相机的另一个已检查帧，例如板擦拿开后的白板
图像。可单独准备这张图的 SAM2 种子，跟踪仍使用拟合时段的 mask。

用 HDF5 的 target_key 配置单个物体，其余物体继承公共设置。例如：

  "objects": {"白板:0": {"candidate_cameras":["RGB_Camera1"],"candidate_frame":184}}

缺少某路有效深度时可设置 allow_incomplete_depth 为 true。可用空的
depth_roots 基于两路轮廓拟合。如果自动三角化得到的初值偏差较大，可提供
initial_pose，其内容与导出的 pose.json 一样。已有可靠尺寸时可用 fixed_scale
固定米制统一尺度。calibration_directory 可指定已核验的跨相机外参目录。
reference 可填写扫描网格路径，供选型完成后的独立对比。

旧数据可用 mask_layout 的 legacy 选项读取单目标 mask；seed_directory 和
mask_directory 可显式绑定既有目录。candidate_models 可按相机指定已生成的
SAM3D 目录，复用时校验 RGB 和 mask 的 SHA256 以及随机种子 42。

六、产物
--------

  <output>/manifest.json                         每个语义目标的状态及产物索引
  <output>/objects/object_NNN/mesh.glb            带颜色的物体坐标系网格
  <output>/objects/object_NNN/pose.json           统一尺度及到 RGBD_0 的刚体变换
  <output>/objects/object_NNN/preview.jpg         六视角网格预览
  <output>/objects/object_NNN/projection/         回投预览、轮廓 IoU 和有效深度误差
  <output>/objects/object_NNN/selection.json     选中的生成帧和视角
  <output>/objects/object_NNN/candidates/        SAM3D 输入、原始网格和对齐记录

pose.json 的 object_to_RGBD0 直接作用于已缩放的 GLB。尺度来自相机标定、
轮廓和可用深度，适合记录估计尺寸。物体移动后的姿态需要逐帧估计。

本地检查：

  .venv/bin/python -m unittest discover -s tests -v
