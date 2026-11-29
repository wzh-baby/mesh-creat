物体 mesh 重建
==============

统一入口：python pipeline.py <流程> <参数>。
主流程 reconstruct 使用多视角条件生成 SAM3D mesh。

固定相机拍摄的桌面操作可直接输入 RealSense RGB-D 录像。录制中的多个目标共用同一套重建、定标、贴图、碰撞与物理估计算子，输出 outputs/raw-assets/<录像名>/assets.zip。

  python3 pipeline.py asset-pipeline ../raw-data/20261125_120018.zip

HDF5、RGB-D ZIP 和单目环绕 MP4 默认清点采样画面中可辨认的全部物体。可重复使用 --target 按编号或清单名称选取物体。独立下载路径和失败原因见输出目录的 delivery.json；其中的总包收录本次成功交付的物体。

默认逐物体使用 Agent 根据实拍证据判断交互。指定 --whole-rigid object-01 可将一个目标作为单一刚体，单独使用 --whole-rigid 则覆盖本次所有目标。
SAM3D 生成初始表面后，Agent 对照实拍检查外形与贴图。可动部件按观测关系组合算子。两类资产均由 USDCraft 估计物理属性。

带标定、多固定机位的 HDF5 桌面插入任务也可直接输入原始录像。

  python3 pipeline.py asset-pipeline ../raw-data/episode_654_183406_60_110125_glove.hdf5

已有 HDF5 配方的资产到物理属性主流程使用 ``asset-pipeline``。它按顺序执行 HDF5 审计、SAM2
掩码、首帧优先的多视角 SAM3D 整体网格、结构部件拆分、几何特征和关系算子、几何对齐
碰撞体、MuJoCo 交互门禁，最后才把通过门禁的结构计划交给 USDCraft 估计物理属性。
主编排器位于 ``scripts/run_asset_pipeline.py``，流程说明和 recipe 字段见
``docs/asset-pipeline.md``。

  python pipeline.py --gpu 0 asset-pipeline configs/asset-pipeline.example.json --plan
  python pipeline.py --gpu 0 asset-pipeline configs/asset-pipeline.example.json

结构算子由 ``structure_operator_dispatch.py`` 集中选择。``screw`` 和 ``thread`` 都
选择共享螺纹算子，``revolute``/``hinge`` 选择铰链算子，``prismatic``/``slider``/
``button`` 选择滑动或控制部件算子。兼容入口仍可单独调用，但不再复制螺纹分支。

一、多视角重建
--------------

  python pipeline.py reconstruct configs/cabinet.multiview.json --plan
  python pipeline.py --gpu 0 reconstruct configs/cabinet.multiview.json
  python pipeline.py --gpu 0 reconstruct configs/cabinet.multiview.json --output outputs/cabinet-new

multiview 是 reconstruct 的兼容别名，二者执行同一份代码。
配置模板：configs/multiview.example.json。柜子、大壶、保温壶、杯子和冰箱的既有
配置也保留在 configs/*.multiview.json，引用本机已提取的图片和 mask。
配置内路径相对于配置文件；--output 相对于当前项目目录。已存在的结果不覆盖。
传统 ``views`` 配置需要选好的同一物体图片和 SAM2 mask。

新主流程支持 ``view_candidates``。每路候选按顺序检查，首项必须是 frame 0，
只有首帧 mask 缺失或像素不足时才打开显式回退帧。``structure_views`` 只登记后续
RGB 图片供部件和结构分析使用，不会送入 SAM3D 生成条件，也不会遍历整条 episode。
因此多视角生成仍使用首帧候选组成的各路 RGB+mask，结构理解使用单独的后续 RGB 证据。

部件级螺旋物体使用 ``partwise``。每个部件独立运行多视角 SAM3D，随后由几何关系编译器
生成螺旋轴、螺距、碰撞体和 MuJoCo 场景。

  python pipeline.py partwise configs/episode_144_sanitizer_partwise_screw.json --plan

整体外观先生成、再按结构接口拆分的物体默认使用 ``visual_mode=whole`` 的
``structure-only`` 流程。它先生成一个完整的带纹理 SAM3D 表面，再按结构 proxy、
语义部件或轴向接口把原始三角面分配给部件；不会为每个部件重新调用 SAM3D，
也不会覆盖整体 mesh。拆分前后会检查源三角面是否完整分配、部件是否为空、纹理是否
导出，并把 ``whole_source.glb``、``face_ownership_report.json`` 和
``texture_manifest.json`` 写入结果。``per_part`` 只在配置中显式指定时作为回退。

把手、泵头、按钮、旋钮和螺纹等细节由结构观察证据声明为 feature；feature compiler
只补建有证据支持的局部几何，SAM3D 的完整表面仍是外观基准。物理属性不在此阶段
估计，必须通过几何对齐和 MuJoCo 交互门禁后才交给 USDCraft。

  python pipeline.py whole-first configs/episode_144_sanitizer_whole_first_structural.json

洗手液这类可拆卸泵头也可使用 ``structured-sanitizer``。该流程沿用蚊香液的参数化
接口建模方式，在整体表面上补建中空瓶颈并装配泵头。

  python pipeline.py structured-sanitizer configs/episode_144_sanitizer_structured.json

默认保留现有算法：consensus、两个阶段融合、前 60% 步融合、strength=0.8。
这是流程入口的整理，没有把把手问题宣称为已修复。背面条件可能影响正面结构，
柜子的诊断结果位于 outputs/cabinet-handle-ablation/诊断报告.txt。

  python pipeline.py reconstruct configs/cabinet.multiview.json --fusion-stages slat --output outputs/cabinet-detail-only

fusion_stages 可在配置或命令行设为 ss、slat 或两者；ss 是粗结构，slat 是细节。
仅细节融合在这条柜子诊断中保留了浅凸起，但不保证真实握持间隙正确。
--mode single / mean / consensus / all 保留为相同输入下的比较选项，默认 consensus。
--mode single 使用主视角作为对照。

二、预处理与预览
----------------

inspect / targets / seeds / track / calibrate / depth 保留用于提取 HDF5、语义目标、
SAM2 分割、相机标定和双目深度。完整用法见 docs/preprocessing.txt。
多视角生成只需要各路 RGB+mask；若用于刚体配准，外参需要另行验证。

  python pipeline.py inspect raw-data/example.hdf5 --output outputs/example
  python pipeline.py targets raw-data/example.hdf5 --output outputs/example/targets.json
  python pipeline.py --gpu 0 seeds --episode outputs/example --prompts outputs/example/targets.json --output outputs/example/seeds

所有网格预览共用一个入口：

  python pipeline.py preview outputs/cabinet-multiview
  python pipeline.py preview outputs/cabinet-multiview/consensus-seed42/mesh.glb

目录输入读取 manifest.json 生成同尺度对照；文件输入绘制六视角。
--three-views 绘制三视图；--clay 去掉颜色显示几何；--font 可指定中文字体。
--door-angle 仅在预览时旋转铰链，不修改 GLB。Front/Back 是模型坐标方向。

三、多视角配置和产物
--------------------

same_object_state=true 表示输入是同一物体且处于同一刚体状态；若提供 timestamp_ms，
每路都必须提供，并通过 max_time_delta_ms 检查。每路需唯一 id、rgb、mask。
anchor=auto 按 mask 面积、清晰度和 reliability 选主视角，也可显式指定 id。
anchor_trials 控制主视角候选数；anchor_weight 控制其相对权重；seeds 指定随机种子。
quality 不是结构完整度得分。unknown_mask 只排除不可靠像素并下调整路权重。
使用 ``view_candidates`` 时，``plan.json`` 会记录每路实际选择的 frame、回退层级和
``structure_views``，便于检查首帧是否缺少部件。

模型权重被冻结，各视角独立编码，再融合 shape latent 的生成更新。相机相关的
位姿 latent 分别积分。consensus 使用方向投票和加权；其符号一致性不是物理
可见性判断，也没有三维部件对应。仅支持 Euler。生成后不编辑局部几何。

  <output>/plan.json                         输入与设置、代码及配置 SHA256
  <output>/manifest.json                     已生成候选索引
  <output>/input-<camera>.png                实际裁剪输入
  <output>/[anchor-<camera>/]<mode>-seed<N>/
      mesh.glb                              模型直接生成的有颜色网格
      prediction_arrays.npz                 粗结构、位姿等预测数组
      run.json                              输入哈希、融合阶段、耗时、显存等
      fusion_trace.json                     各步融合记录
      pipeline_resolved.yaml                推理时使用的模型配置

每份多视角配置对应一个物体。多个物体使用各自的输出目录。选定候选后，用
export-rigid 在该物体目录下导出交付件。已有 GLB 也可以直接导出。

  python pipeline.py export-rigid outputs/object/consensus-seed42/mesh.glb --output outputs/object/rigid
  python pipeline.py export-rigid textured.glb --output outputs/object/rigid --existing-usdz physics.usdz

  rigid/mesh.obj                            带顶点法线及 UV 的三角网格
  rigid/mesh.obj.mtl                        OBJ 材质，map_Kd 使用 mesh.png
  rigid/mesh.png                            RGB 颜色贴图，经 UV 展开烘焙
  rigid/mesh.usdz                           带内嵌贴图及碰撞几何的单刚体，零关节

刚体交付三角面预算为 100,000。较密的网格先简化再从原网格采样颜色。新 USDZ
使用自动凸分解近似碰撞。物体内腔需要精确碰撞时可沿用已有的 USDZ。若重建计划
记录了已知的 meters_per_unit，导出时用 --meters-per-unit 传入；否则新 USDZ
记录为未测量的模型尺度。

状态 generated_not_structure_verified 表示已生成但没有自动证明结构正确。
封闭性和轮廓重合度不能证明把手、内部或铰链正确，生成式 mesh 默认也没有可动关节。

四、环境与代码布局
------------------

Python 3.11，SAM2 与 SAM3D 的依赖分别见 requirements.lock.txt 和
requirements.sam3d.lock.txt。第三方源码与权重位置、版本见 docs/preprocessing.txt。
运行 SAM3D/预览需要相应 CUDA 环境。若没有 .venv/.venv-sam3d，入口使用当前激活的 Python。
可通过 DATA_PYTHON/MESH_PYTHON/MUJOCO_PYTHON 或 --python-data/--python-mesh/--python-physics 指定解释器；
CUDA_HOME/PYTHONPATH 等仍需由运行环境正确设置。

  pipeline.py                         统一入口与运行环境选择
  scripts/run_sam3d_multiview.py       多视角主流程
  scripts/multiview_inputs.py         输入校验、裁剪和视角权重
  scripts/multiview_fusion.py         分阶段生成融合
  scripts/sam3d_common.py             模型加载器与文件工具
  scripts/export_rigid.py             按需导出带贴图 OBJ 与刚体 USDZ
  scripts/preview_mesh.py             统一文件/目录预览

一次性把手消融脚本、重复预览脚本、废弃大壶配置和失效打气筒配置已从工作代码删除。
整理前的代码快照位于 outputs/code-cleanup-backup/before-cleanup.tar.gz，清理清单
在同目录。原始数据、模型权重、历史 mesh、诊断图和报告保留。

  python -m unittest discover -s tests -v
Collision compilation
---------------------

Collision meshes are compiled from the same per-part visual OBJ after
structure and geometric features are complete. The default mode preserves the
source vertices, faces, coordinate frame, and envelope. It records source and
collision geometry hashes in ``collision_plan.json``. MuJoCo preview reads the
compiled collision files and does not create object-specific proxy geometry.

  python pipeline.py compile-collision outputs/<asset>/structure_plan.json \
    --output outputs/<asset>/collision

The interactive path rejects convex-envelope policies. This keeps cavities,
thread interfaces, and other geometric details identical between visual and
collision meshes.

Interaction contract and MuJoCo gate
=====================================

Run the fail-closed interaction stage before the USDCraft physics handoff:

  python pipeline.py interaction outputs/<asset>/structure_plan.json \
    --output outputs/<asset>/interaction

The stage validates the part graph, relation evidence, interface dimensions,
screw pitch and turn height, derives collision meshes from the same part OBJ,
and runs a MuJoCo motion test.  A failed run leaves
``interaction_validation.json`` and sets ``ready_for_usdcraft=false``; it does
not produce an interactive handoff.  If the host Python has no MuJoCo, pass
``--mujoco-python .venv-mujoco-preview/bin/python``.

The contract covers cabinet hinges, drawer sliders, bottle/sanitizer screws,
and buttons or knobs.  Thread dimensions may come from paired compiled feature
hypotheses; mosquito-liquid dimensions are not used as global defaults.

Automatic USDCraft physics handoff
===================================

After a structure-only plan is ready, run the combined physics stage.  It first
compiles geometry-aligned collision meshes and runs the MuJoCo interaction gate.
Only a passed interaction manifest is handed to the pinned USDCraft runtime.

首次部署固定版本运行时：

  python scripts/setup_usdcraft.py --install
  python scripts/setup_usdcraft.py --check

  python pipeline.py physics outputs/<asset>/structure_plan.json \
    --image raw-data/<evidence>.png \
    --output outputs/<asset>/usdcraft-physics

The stage writes a sidecar pipeline report, a physics-only USDCraft config, and
the final URDF, USDZ, Isaac USD, physics estimates, and validation reports.  A
rigid object may have zero joints.  Articulated objects must pass every required
joint and motion check before USDCraft runs.  Visual meshes and structure
relations are kept authoritative throughout the physics stage.

单目环绕视频与万向脚轮
--------------------

对于静止物体的环绕拍摄，asset-pipeline 接受 MP4。已审核的视频配置按文件的
SHA-256 保存在 configs/video。运行已有椅子数据时可直接使用主入口。

    python3 pipeline.py asset-pipeline ../raw-data/6a9a70f50bb9e8b0db3a841762fba9be.mp4 --output outputs/office-chair

对于新视频，使用 --video-config 配置目标的归一化正负点、取帧步长、同一表面上
两个可见尺度端点及其距离。相机位姿由 COLMAP 恢复，目标轮廓提供米制配准参考。SAM3D 初始网格经配准和照片投影后，沿用与 HDF5、ZIP 相同的逐目标复核、结构和 USDCraft 阶段。单目标资产包为 asset.zip。
相同命令可复用检查点，--plan 可查看哪些阶段需要运行。
