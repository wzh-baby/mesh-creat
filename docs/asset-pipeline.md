# 通用资产到物理属性主流程

主入口是 `pipeline.py asset-pipeline`。它只负责编排已有阶段，每个阶段保留自己的
模型和校验实现，阶段之间通过解析后的配置、网格和 manifest 传递结果。

```text
HDF5
  -> inspect_episode.py
  -> SAM2 mask（recipe.sam2.prompts）
  -> 多视角 SAM3D 整体带纹理 mesh
  -> structure workflow 按部件拆分和结构特征编译
  -> operator dispatch 根据 joints/features 选择算子
  -> 几何对齐碰撞体 + MuJoCo 交互门禁
  -> USDCraft 物理属性估计
```

## 运行

复制 `configs/asset-pipeline.example.json` 并按物体替换路径。`sam2.prompts`、
`sam3d.config` 和 `structure.config` 是必需项。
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
    "backend": "provider",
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
