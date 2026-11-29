# 通用资产到物理属性主流程

主入口是 `pipeline.py asset-pipeline`。它只负责编排已有阶段，每个阶段保留自己的
模型和校验实现，阶段之间通过解析后的配置、网格和 manifest 传递结果。

## 自动重建

HDF5、RealSense ZIP 及已配置尺度参考的静态环绕 MP4 共用逐物体的重建后处理。三类录像均支持多个目标。用同一条命令处理不同物体，例如

```sh
python3 pipeline.py asset-pipeline ../raw-data/recording.zip
python3 pipeline.py asset-pipeline ../raw-data/recording.h5
python3 pipeline.py asset-pipeline ../raw-data/recording.zip --whole-rigid object-01
```

HDF5 入口同时接受旧式 episode 和多 RGBD 相机录制的 clip。clip 使用文件声明的毫秒同步容差，保留小数时间戳。以 RGBD_0 为参考，逐台用同步彩色图像验证外参，至少两个可用视角才进入重建。默认从采样时间线清点可逐件辨认的物体，包括同时出现的操作物和静止物，也包括稍后才进入画面的物体。同类物体逐实例编号。用可重复的 `--target` 按清单中的名称或编号筛选，例如 `--target object-01 --target object-03`。筛选保留原编号。显式的目标标注、跟踪种子或单物体配方仍表示调用方已指定目标。单目环绕视频中的各实例共享相机重建的尺度，可在视频配置中提供尺度参考或 `scale_m_per_sfm_unit`。

1. 从录像清点目标并选择实拍视图，生成 SAM2 掩膜。Agent 对照目标裁剪和操作时序，为每个实例给出整体刚体、关节结构或需要复核的判断。可重复传入 `--whole-rigid OBJECT`，省略编号时对本次全部目标生效。
2. SAM3D 生成初始 mesh。用标定轮廓、深度或视频尺度参考定标，烘焙实拍贴图。Agent 对照实拍检查几何和外观。局部变形在已有网格上完成，贴图修订使用通过投影检查的照片，候选修订需要另一个实拍视图支持。
3. 刚体生成单 link、零关节的计划。交互物体按父子关系分配原始表面，组合旋转、连续旋钮、滑动、螺纹、万向脚轮等算子。不可辨识的运动或参数会进入复核。
4. 按最终几何生成碰撞并执行 MuJoCo 检查。USDCraft 根据同一套交接格式估计质量、惯量和接触参数，在有活动部件时估计关节参数。导出的物理值与估计依据按字段核对。
   几何阶段可输出凸组件候选。碰撞编译器对照最终部件 mesh 检查候选来源、凸性、包围盒、投影轮廓及表面深度，候选失效时根据最终表面重新编译。
5. 每个通过导出复核的物体立即发布独立的 `deliveries/<编号>-<名称>.zip`。输出根目录的 `delivery.json` 逐件记录处理状态、交付状态、可下载的相对路径以及失败原因。批次结束后从已发布的物体包生成 `assets.zip`（环绕 MP4 只选一个物体时兼容 `asset.zip`）。部分成功时清单标为 `partial`，总包只收录成功项。可选场景验证或总包生成失败时，已发布的物体包仍可使用。物体目录下的 `decision/decision.json`、`refinement/surface_result.json` 和 `physics/physics_validation.json` 分别记录交互判断、表面修订和物理估计。主流程按阶段缓存，改变刚体覆盖选项可复用同一实例的 SAM3D 结果。

需要跳过物理估计时，传入 `--prompt "不需要物理属性"` 或 `--no-physics`。JSON 配方也可设置 `"prompt": "不需要物理属性"`。

```sh
python3 pipeline.py asset-pipeline ../raw-data/recording.zip --prompt "不需要物理属性"
```

这条路径在每个物体通过 MuJoCo 碰撞检查后直接打包。压缩包包含带贴图的 mesh、碰撞组件、结构和检查报告。`validation.json` 和交付清单会记录 `physics_estimation: skipped`，供下游区分两类资产。

只重新交付已有结果可运行 `python3 pipeline.py deliver <运行输出目录>`。该命令读取本次运行的处理状态和阶段校验和，复用已验证的物体包，补打缺失的包并更新交付清单。

### 自动流程的交付文件

原始 HDF5、RealSense ZIP 和环绕 MP4 的最终压缩包使用同一份文件清单。解压后先读根目录的 `asset_manifest.json`。版本 1 的 `objects[]` 记录物体编号 `id`、包内目录 `root` 和相对此目录的完整文件列表 `files`。`scene_files` 列出相对压缩包根目录的录像级产物。读取文件时按 `root / files[i]` 定位，可兼容单物体平铺、多物体以及带插入场景的目录结构。

| 每个物体的产物 | 内容 |
|---|---|
| `visual.glb`、`orthographic.jpg` | 最终外观模型和带贴图三视图 |
| `collision-wireframe.png` | 按部件静止位姿装配的碰撞几何线框预览 |
| `model.urdf`、`model.usdz`、`usdcraft/` | 仿真模型、物理验证和引用的网格与贴图 |
| `physics.json`、`validation.json` | USDCraft 估计值及验证结果 |
| `fit.json`、`decision.json`、`surface_result.json`、`selected-views.json`、`fidelity.json` | 定标、刚体或交互判定、表面修订、选帧和导出复核 |
| 整体刚体的 `visual.obj`、`visual.obj.mtl`、`visual.png`、`collision/hull-*.obj`、`model.xml` | 可独立读取的贴图网格、凸碰撞组件及 MuJoCo 场景 |
| 按需提供的 `operator_dispatch.json`、`perforations.json` | 对应算子和孔洞结构的处理记录 |

多目标 HDF5/ZIP 的总包保留 `targets.jpg`。通过配对插入检查时另含 `insertion.xml`、`insertion-validation.json`、`release-validation.json` 和 `collision-section.png`。历史压缩包及单独打包的预览资产可能只含其中部分文件。

### RealSense 录像

固定相机拍摄的桌面刚体操作可以直接运行以下命令。只需替换录像路径，多个目标会分别生成资产。

```sh
python3 pipeline.py asset-pipeline ../raw-data/20261125_120018.zip
```

输入包含 `metadata.json`、逐帧 RGB 和对齐深度的二进制流。内参优先读取当前录像。缺失时会从同目录其他 ZIP 查找序列号和分辨率都匹配的内参，并在 `recording.json` 记录来源及跳过的相机。度量拟合使用针孔投影近似。

主流程从采样时间线清点实例，对入选实例生成 SAM2 掩膜，再选择同一实例的多帧 RGB-D 输入 SAM3D。几何校正由支撑平面、测距点和轮廓拟合驱动。对浅而近圆、观测充分的表面，还会拟合径向高度。照片投影和生成纹理的覆盖情况见每个对象的 `fit.json`。

首次运行通常写入 `outputs/raw-assets/<录像名>/`。再次输入同一份 HDF5 或 ZIP 时，会按源文件 SHA-256 查找已有运行。也可用 `--output` 指定已有或新建的运行目录。旧版运行会先核对来源和已有产物。使用 `--plan` 可预览逐阶段的 `reuse`、`adopt`、`run` 及其原因。每个物体分别记录选图与掩膜、SAM3D、几何拟合与贴图、碰撞、物理导出和预览的依赖。已识别的插入操作会执行原孔位、实心区域对照和重力释放检查。单物体包和本次可交付物体的总包各自原子发布。

可用 `--physics-overrides 参数.json` 指定物体的物理参数。例如 `{"object-02":{"dynamic_friction":0.4,"density_kg_m3":1050}}`。也支持 `static_friction` 和 `restitution`。每次调用以此次提供的参数为准，省略时使用默认估计。

打开 `targets.jpg` 可以核对实例编号。资产目录含最终可视网格、USDCraft 导出的碰撞与物理模型、贴图及复核记录。整体刚体还提供带实拍贴图和碰撞网格的 MuJoCo 场景。自动流程使用已配置的 Codex CLI 做视觉复核及调用 USDCraft。默认设置会在最终打包前再进行一次实拍对照。`--fidelity-review evidence` 仅切换最终复核方式。

对于已经量测过截面的 RGB-D 旋转体，`--geometry-overrides` 可指定
`registered_radial_profile`，提供米制轮廓、逐帧姿态、掩膜和原始录像哈希。
至少两帧留出观测用于检验形状，需要与贴图锚帧有足够的轴向视角差异。
未观测区域保留补全比例，印刷内容只从配准通过的实拍区域取样。

RGB-D 自动选图需要在采样帧中能跟踪目标，并有足够的有效深度估计支撑面。

## HDF5 配方运行

复制 `configs/asset-pipeline.example.json` 并按物体替换路径。使用手工结构配置的配方需填写
`sam2.prompts` 和 `sam3d.config`。可动资产还需填写 `structure.config`。
`physics.image` 可省略，默认使用 inspect 生成的首帧 `RGB_Camera0.png`。

```json
{
  "source_hdf5": "../raw-data/example.hdf5",
  "output": "../outputs/example-asset-pipeline",
  "sam2": {
    "prompts": "../configs/example-prompts.json",
    "output": "sam2"
  },
  "sam3d": {
    "config": "../configs/object.multiview.json",
    "output": "sam3d",
    "mode": "consensus"
  },
  "structure": {
    "config": "../configs/object.structure.json",
    "workflow": "structure_only",
    "output": "structure"
  },
  "physics": {
    "backend": "codex",
    "output": "physics",
    "interaction_output": "interaction"
  }
}
```

在结构配置中用 `${SAM3D_MESH}` 作为整体网格占位符。`structure_only` 使用
`source_mesh`，参数化的兼容工作流使用 `whole_mesh`，主入口会在 SAM3D 完成后统一绑定
同一个网格。

```bash
python pipeline.py --gpu 0 asset-pipeline configs/asset-pipeline.json --plan
python pipeline.py --gpu 0 asset-pipeline configs/asset-pipeline.json
```

`pipeline.py` 会把数据、SAM3D 和 MuJoCo 的隔离 Python 运行时传给编排器。直接运行
`scripts/run_asset_pipeline.py` 时则使用当前 Python。

## 刚体物理估计

整件资产按单一刚体交付时，在 recipe 中设置 `physics.rigid: true` 并省略 `structure`。
SAM3D 输出直接进入碰撞验证和 USDCraft 物理估计。`physics.meters_per_unit` 可显式提供
标定尺度，也可以沿用重建配置的 `meters_per_unit`。

已有整体网格时可以直接运行物理入口。

```bash
python pipeline.py physics /path/to/body.glb --rigid --meters-per-unit 1 \
  --image /path/to/object.png --output outputs/object-physics
```

`--meters-per-unit 1` 适用于已经以米为单位定标的网格。刚体碰撞验证检查有限状态和几何，
物理估计仍包括质量、质心、惯量和接触参数。`--prepare-only` 可先验证输入并生成 USDCraft
配置，供稍后执行物理估计。

## 算子选择

算子选择集中在 `scripts/structure_operator_dispatch.py`。

| 结构声明 | 算子 | 几何阶段 |
| --- | --- | --- |
| `screw`、`thread` 或同类 feature | `thread` | 共享螺纹接口编译器，包含配合尺寸和螺距检查 |
| `revolute`、`hinge`、`rocker`、`knob` | `hinge` | 结构特征编译器 |
| `prismatic`、`slider`、`guide`、`button` | `slider` | 结构特征编译器 |

因此矿泉水瓶和洗手液只要在结构计划中声明螺纹关系，就会走同一个 `thread` 算子。
几何外形由 SAM3D 整体表面提供，算子只补充有证据支持的接口几何和关系检查，不估计
质量、惯量或摩擦。

`structure_only`、`structured-sanitizer` 和 `whole-first` 仍保留为兼容入口，但都通过
同一个 dispatcher，不再各自维护螺纹分支。MuJoCo 交互门禁通过后，`run_physics_pipeline.py`
才调用 USDCraft，失败会停止物理属性估计。

### 通过 ChatGPT 登录运行后台物理任务

项目的物理估计统一通过 USDCraft 调用 Codex CLI。配方可以省略 `physics.backend`，旧配方若指定其他值，需改为 `codex`。

API 服务可将任务交给固定 Linux worker，复用同一个物理入口。以 worker 的非 root
服务账号执行一次 `codex login`，选择 ChatGPT。服务进程使用这个账号的持久化登录目录；
通过 `USDCRAFT_CODEX_MODEL` 和 `USDCRAFT_CODEX_REASONING` 成对指定该账号能使用的模型和
推理级别，生成的物理配置会记录这两个值。若部署使用项目里的 Playwright 浏览器缓存，
同时将 `PLAYWRIGHT_BROWSERS_PATH` 指向已安装的缓存绝对路径。

在由外层容器或虚拟机单独隔离任务的 worker 中，将
`USDCRAFT_ALLOW_UNSANDBOXED=1` 加入服务启动环境一次。项目的视觉调用和 USDCraft
启动的 Codex 子进程只使用外层隔离。省略此设置时沿用原有的 Codex 沙箱配置。
部署时可用 `python3 scripts/setup_usdcraft.py --check-codex-worker` 检查当前模式能否
在 Author 目录执行写入；该检查不调用模型，也不在逐物体流程中执行。

部署验收使用已有资产的物理配置（输出目录须为新目录），运行
`.venv-mujoco-preview/bin/python scripts/run_usdcraft.py CONFIG --direct --max-repairs 0`。
验收依据是输出中正式的 `manifest.json.record_id`、通过的 `physics_validation.json`
以及估计记录与导出参数的一致性。这个入口可复用已有 mesh、实拍图和已验证的碰撞清单。

## 从录制识别交互结构

自动配方可用 `target_key` 指定一个 HDF5 元数据实例，例如 `微波炉:0`。使用 `structure.workflow = "auto"` 时，该实例走上文的自动判断和 SAM3D 表面复核。配方附带旧式观测文件时，使用其中的录像哈希、实例标识和已知参考帧辅助选图。已有旧格式清单的配方在其输出目录的 `instances/` 下保存新的逐物体清单。

显式指定 `structure.workflow = "reviewed_observations"` 可以复用已有的标定部件、开门姿态和内腔标注。以下参数和产物用于这个显式编译入口。

闭合状态的同步观测用于 SAM2 分割和多视角 SAM3D 整体重建。无原生深度图时，该路线从多视角角点拟合矩形包络，光线与包络的交点提供推断的 pointmap。SAM3D 权重沿用本地 ModelScope 缓存。运行环境使用 `DATA_PYTHON`、`MESH_PYTHON` 和 `MUJOCO_PYTHON`；几何与物理环境的依赖在 `requirements.articulation.txt` 中。配置 `sam3d.runtime` 可指定包含 `cuda121`、`torch-hub` 和 `render-gl` 的本地运行目录，也可预先设置对应环境变量。

面板和滑动件通过多帧刚体运动与独立机位的重投影选择关节。标记为旋钮的部件使用无角度限位的连续转轴，可以向任一方向转动任意圈数。记录中的实际运动单独写入 `motion_evidence.json`，未拍到转动的旋钮也保留该交互约定。MuJoCo 验证分别驱动每个旋钮正反转至少两圈。

具有内部空间的机身可提供多个 `interior_frames`。在 `cavities[].views` 中按相机和参考帧标注开口边界、可见壁缝及附件盘沿。至少两个标定机位用于拟合，一个独立机位用于复核。开口可选矩形、圆形或有序多边形。模型从可见轮廓建立内壁，有足够的后缘对应点时可重建分片平面的后壁，否则用外壳和最深的可见证据约束后壁深度。独立盘沿生成固定圆盘部件。`interior_evidence.json` 区分实测几何和推断表面，独立机位误差以原图像素报告。旧版仅有 bounds 的内腔以推断几何保留。

导出包括带贴图的开门与关门 GLB、分件 GLB、外置 PNG、凸碰撞体、MuJoCo XML 及 USDcraft 交接配置。对有开口测量的资产，验证器用箱形探针沿采样路径放入和取出，在重力下检查承托与带载关门、开门。图片和便携资产包写入输出目录下的 `review/`。`physics.prepare_only` 控制是否执行后续物理估计。

`physics.prepare_only = true` 会运行碰撞、MuJoCo 验证并产出 USDCraft 输入。设为 `false` 时继续通过 USDCraft 调用 Codex CLI。零关节物体沿用刚体物理交接。重复运行同一配方会核对已完成阶段的产物哈希，并从缺失或失败的阶段继续。输入或标注改变后使用新的输出目录。

### Adaptive collision compilation

New collision, interaction, physics and rigid-export runs compile metric collision
proxies by default. Existing `convex_components` are reused in each part's local
frame. Without authored proxies the compiler uses transformed scene instances,
simplifies closed solids before decomposition and checks concave covers before
accepting them. Open sheets need consistent orientation to form a thin shell.
For complex hollow geometry, supplying the intended simulation components can
avoid expensive inference of an entirely new decomposition.

Mark a separate print surface with glTF node or mesh extras `role: texture_only`.
Names ending in a whole token such as `label`, `decal` or `sticker` also identify
printed surfaces. An explicit structural role takes precedence. Name authored
decal colliders after the source node when passing prebuilt `convex_components`.
The adaptive compiler records excluded surfaces under `texture_only`. Rigid
export and adaptive physics handoff bake visible print color onto nearby
structural surfaces and omit the separate print geometry from the rendered asset.
The input mesh stays available for subsequent bakes.

Dense, connected, genus-zero solids can bypass decomposition when a contracted
copy of the convex hull fits entirely inside the solid. The contraction bounds
the outward error by half the contact budget. A rejected candidate continues
through the normal decomposition path.

The ordinary distance budget is 0.25% of the component diagonal, capped at
0.5 mm. Support bands use one quarter of this budget. Optional part-local
`contact_regions` are pairs of XYZ minimum/maximum corners in source units.
Joint parts receive the tighter budget throughout, additionally limited by 10%
of the supplied positive clearance. Convex reduction refines failing facets
with original support vertices. The recorded inward bound is relative to
each reference hull. Decomposition of a visual surface is a separate operation.

Each part in `collision_plan.json` lists the simulator components, hashes, face
counts and error budgets. For new complex concave surfaces the CoACD reference
decomposition also reports added and missing solid volume versus the source;
the per-hull simplification bound applies after that decomposition. Parts with
known joint clearances or protected contact regions use solid clipping instead. Rebuilds
reuse component results under `$XDG_CACHE_HOME/mesh-creat/collision` (default
`~/.cache/mesh-creat/collision`). Override with `COLLISION_CACHE_DIR`.
Use `compile-collision --mode geometry_aligned`, `physics --collision-mode
geometry_aligned` or recipe field `physics.collision_mode` to request exact
source topology. Existing curated USDZ passthrough retains its authored physics.

### 实拍外观

默认流程在确定最终几何后烘焙实拍颜色。自动结构化配方使用已标定固定机位、逐帧配准通过的腕部帧、对应时刻的关节姿态和部件遮挡掩码。对齐失败的腕部帧及原因见 `structure/photo_registration.json`。独立生成的腕部资产无需放入主流程。

刚体和显式分件配方默认从 SAM3D 配置的 `views` 和 `view_candidates` 读取原始图像和掩码。也可以在同一配置中提供 `appearance.views` 指定候选观测。每项包括 `rgb`、白色代表目标的 `mask`、`camera`、`frame`，可选 `unknown_mask` 排除手部和其他遮挡。相机内参取自采集标定，或由该项提供像素坐标下的 3×3 `intrinsics` 和 OpenCV `distortion`。使用原分辨率图像。资产到相机的姿态通过表面特征估计并用独立匹配点复核。可提供 4×4 `camera_from_asset` 与至少四个独立 `check_points`，每点含资产坐标 `xyz` 和原图像素 `pixel`。活动部件若偏离参考姿态，在 `part_poses` 中提供各部件从静止资产坐标到该帧资产坐标的变换。

贴图报告以表面积统计实际照片、原纹理及保守补全的占比，按相机与帧记录贡献。缺少可验证的姿态时保留源外观。刚体的最终 GLB 和 PNG 位于 `appearance/`，结构化资产沿用原有分件路径。通过 MuJoCo 验证后，`interaction/asset.xml` 加载相同的贴图，组 2 为可视网格，组 3 为碰撞体。`interaction/interaction_validation.xml` 供接触验证使用。

对于 SAM3D 原始 GLB，若模型与锚帧 RGB 的哈希均匹配生成记录，还会用保存的布局姿态初始化配准。该姿态必须通过目标轮廓和独立图像特征点检查才可用于贴图。
