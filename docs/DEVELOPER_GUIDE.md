# 3D Eval Framework Developer Guide

本文档面向本仓库的开发者，目标是让你在不依赖口头交接的情况下，快速理解当前框架设计、完成本地运行、并安全地继续扩展。

本文覆盖：
- 架构设计与核心原则
- 代码结构与模块职责
- 配置体系与数据契约
- 运行链路与输出产物
- 模型适配器与数据源扩展方式
- 常见故障与排查建议
- 未来演进建议

## 1. 项目定位

该项目是一个面向 3D 视觉模型评估的统一框架，核心目标是：
- 用一套一致的推理流程评估异构模型（当前支持 `VGGT`、`Pi3`、`DA3`）。
- 使用配置驱动（YAML）控制数据、模型和输出目标。
- 通过工厂模式（Factory）隔离模型与数据源差异。
- 通过统一容器（`ModelOutputContainer`）隔离推理与落盘逻辑。

## 2. 核心设计原则

### 2.1 Config-Driven

所有运行关键参数都来自配置文件：
- 数据集来源、采样策略、预处理参数
- 模型名称、权重、设备
- 输出目标列表、保存目录

入口只读取配置并组装模块，不硬编码某个具体模型或数据集。

### 2.2 插件式扩展

通过工厂模式实现“新增实现，不改主流程”：
- 模型侧：`ModelFactory` + `BaseAdapter`
- 数据侧：`DatasetFactory` + `BaseDataset`

新增模型或数据源时，主流程（`main.py` / `InferenceEngine`）无需修改。

### 2.3 统一数据契约

各模型输出千差万别，统一收敛到 `ModelOutputContainer`，使：
- `InferenceEngine` 不关心模型细节
- `ResultWriter` 只处理标准字段，不耦合模型输出字典格式

### 2.4 输出目标列表控制

`output_targets` 是框架输出开关，支持按需导出：
- `depth_map`
- `point_cloud_ply`
- `camera_pose`
- `ray_map`
- `intrinsics`

`InferenceEngine.validate_targets()` 会校验目标是否被当前模型支持，防止无效配置静默运行。

## 3. 目录结构与职责

```text
.
├── configs/
│   ├── base.yaml
│   ├── eval_vggt.yaml
│   ├── eval_pi3.yaml
│   └── eval_da3.yaml
├── docs/
│   └── DEVELOPER_GUIDE.md
├── src/
│   ├── core/
│   │   ├── engine.py
│   │   └── structs.py
│   ├── data/
│   │   ├── base.py
│   │   ├── factory.py
│   │   ├── dataset.py
│   │   ├── vitra_dataset.py
│   │   ├── vitra_dataset_s.py
│   │   └── sampler.py
│   ├── models/
│   │   ├── base.py
│   │   ├── factory.py
│   │   ├── vggt_adapter.py
│   │   ├── pi3_adapter.py
│   │   └── da3_adapter.py
│   └── io/
│       └── writer.py
├── third_party/
│   ├── vggt-main/
│   ├── Pi3-main/
│   └── Depth-Anything-3-main/
├── main.py
├── requirements.txt
└── README.md
```

模块职责：
- `main.py`: 读取配置、设置随机种子、组装引擎并执行。
- `src/core/engine.py`: 推理主循环，衔接 dataloader、adapter、writer。
- `src/core/structs.py`: 统一输出容器 `ModelOutputContainer`。
- `src/data/*`: 数据抽象、数据源工厂、采样策略。
- `src/models/*`: 模型抽象、模型工厂、第三方模型适配器。
- `src/io/writer.py`: 输出落盘实现。

## 4. 运行时全链路

一次完整运行的调用链如下：

1. `main.py`
- `parse_args()` 读取 `--config`
- `load_config()` 加载 YAML
- `setup_seed()` 设定随机种子
- `build_engine()` 构建 dataset / dataloader / adapter / writer
- `engine.run()` 执行评估

2. `build_engine()`
- `DatasetFactory.create(dataset_cfg)` 构建数据集
- `build_sample_indices()` + `SampledDatasetLoader` 构建采样迭代器
- `ModelFactory.create(model_cfg)` 构建 adapter
- `adapter.load_model()` 加载模型权重
- 创建 `ResultWriter` 与 `InferenceEngine`

3. `InferenceEngine.run()`
- 校验 `output_targets`
- 逐 sample 调 `run_single()`
- `adapter.forward()` 得到 `ModelOutputContainer`
- `writer.save()` 按目标列表落盘

4. `ResultWriter.save()`
- 遍历 `output_targets`
- 调目标对应私有保存函数
- 不可用字段写 warning，不中断流程

## 5. 配置文件规范

参考 `configs/base.yaml`：

```yaml
task_name: "base_eval_task"
random_seed: 2024

dataset:
  name: "vitra"
  root_dir: "./data/images/"
  recache_index: false
  sampling:
    mode: "random"
    count: 100
  preprocess:
    resize: [512, 512]
    normalize: true

model:
  name: "vggt"
  weights: "./checkpoints/model.pth"
  device: "cuda:0"

output_targets:
  - "depth_map"

save_dir: "./outputs/default_results/"
```

关键字段说明：
- `dataset.name`: 数据源工厂 key，当前支持 `vitra`（默认精简版）、`vitra_s`、`vitra_full`、`image`。
- `dataset.root_dir`: 数据根目录。
- `dataset.recache_index`: 是否强制重建索引。`false` 时若缓存存在则直接读取，不存在则自动重建。
- `dataset.sampling.mode`: `random` 或 `sequential`。
- `dataset.sampling.count`: 采样样本数。
- `dataset.preprocess`: 传给 dataset 的预处理参数。
- `model.name`: 模型工厂 key，支持 `vggt`、`pi3`、`da3`。
- `model.weights`: 本地权重路径 / 目录 / HuggingFace repo id（由 adapter 自行解释）。
- `model.device`: 设备字符串，如 `cuda:0` / `cpu`。
- `output_targets`: 输出目标列表。
- `save_dir`: 输出根目录。

## 6. 数据层（Data）设计

### 6.1 抽象基类

文件：`src/data/base.py`

`BaseDataset` 抽象了统一构造参数：
- `root_dir`
- `preprocess_cfg`
- `extra_cfg`

必须实现：
- `__len__`
- `__getitem__`

### 6.2 数据工厂

文件：`src/data/factory.py`

`DatasetFactory._REGISTRY` 当前注册：
- `"vitra" -> VitraDatasetS`（默认）
- `"vitra_s" -> VitraDatasetS`
- `"vitra_full" -> VitraDataset`
- `"image" -> ImageDataset`

`DatasetFactory.create(dataset_cfg)` 行为：
- 读取 `dataset_cfg["name"]`（缺省为 `vitra`）
- 抽取 `root_dir`、`preprocess`
- 自动将其余字段作为 `extra_kwargs` 传入数据集构造函数

### 6.3 默认 VitraDatasetS（已实现）

文件：`src/data/vitra_dataset_s.py`

`VitraDatasetS` 当前已实现为 PKL 级数据集，核心行为：
- 递归扫描 `root_dir` 下全部 `pkl`（包含子目录）
- 最多读取 10000 个 `pkl`（超出后停止继续扫描）
- 每个 `pkl` 仅暴露 1 个样本：固定读取 `clip_index=0` 且 `frame_index=0`
- 索引缓存固定写入 `root_dir/.vitra_index_cache_s.pkl`，缓存内容为发现到的 `pkl paths`
- 仅使用 `recache_index` 控制缓存策略：`true` 强制重建；`false` 优先读缓存，若不存在则自动重建
- 扫描阶段支持 `tqdm` 进度可视化（可用 `show_progress` 开关）
- 返回统一契约：
  - `image_tensor: torch.Tensor[C,H,W]`
  - `meta_info: {name, shape, pkl_path, clip_index, frame_index, ...}`
- 支持基础预处理：`resize`、`normalize`

`VitraDataset`（文件：`src/data/vitra_dataset.py`）保留完整版行为：
- 对所有有效帧建立全局索引并缓存完整 meta 信息
- 缓存文件为 `root_dir/.vitra_index_cache.pkl`
- 适合需要 frame 级遍历的任务

说明：`ImageDataset` 仍是抽象占位基类，默认推荐使用 `dataset.name: "vitra"`（即 `VitraDatasetS`）。

### 6.4 采样策略

文件：`src/data/sampler.py`

`build_sample_indices(dataset_size, cfg)`：
- `sequential`: 返回前 `count` 个样本
- `random`: 依据 `seed` 无放回采样
- 自动截断 `count` 到 `dataset_size`

当 `dataset.name` 为 `vitra`/`vitra_s` 时，`dataset_size` 表示 PKL 文件数，因此 `count` 表示抽样多少个 PKL 文件。  
当 `dataset.name: "vitra_full"` 时，`dataset_size` 表示有效帧总数。

### 6.5 SampledDatasetLoader 适配

文件：`main.py`

`SampledDatasetLoader` 将 `dataset[idx]` 的返回值统一包装给 `InferenceEngine`，支持：
- `dict`（优先读取 `meta_info` / `meta`）
- `(image_tensor, meta_info)` tuple/list
- 其他类型会被包装成 `{"image_tensor": sample, "meta_info": {...}}`

建议 dataset 实现统一返回：
```python
{
  "image_tensor": torch.Tensor,
  "meta_info": {
    "name": "xxx.png",
    "shape": (H, W),
    ...
  }
}
```

## 7. 模型层（Models）设计

### 7.1 抽象基类

文件：`src/models/base.py`

`BaseAdapter` 统一接口：
- `load_model()`
- `forward(image_tensor, meta_info) -> ModelOutputContainer`

统一属性：
- `name`
- `supported_targets`
- `weights_path`
- `device`

### 7.2 模型工厂

文件：`src/models/factory.py`

当前注册：
- `vggt -> VGGTAdapter`
- `pi3 -> Pi3Adapter`
- `da3 -> DA3Adapter`

### 7.3 第三方源码集成策略

所有 adapter 都遵循“局部 `sys.path` 注入”策略：
- 只在 adapter 内注入对应 `third_party` 路径
- 不在 `main.py` 或全局修改 `sys.path`
- 降低不同第三方依赖冲突风险

### 7.4 VGGTAdapter

文件：`src/models/vggt_adapter.py`

能力：
- 权重加载：本地 checkpoint / `VGGT.from_pretrained(repo_id)`
- 输入规整：`[C,H,W] / [B,C,H,W] / [B,T,C,H,W]`
- 输出映射：
  - `depth` -> `container.depth`
  - `depth_conf` -> `container.confidence`
  - `world_points` -> `container.points_3d`
  - `pose_enc -> (extrinsics, intrinsics)` -> `container.pose/intrinsics`

### 7.5 Pi3Adapter

文件：`src/models/pi3_adapter.py`

能力：
- 权重加载：本地 checkpoint（自动尝试 Pi3X/Pi3）或 HF
- 输入规整：`[C,H,W] / [B,C,H,W] / [B,N,C,H,W]`
- 输出映射：
  - `points` 或 `local_points` -> `points_3d`
  - `local_points[...,2]`得到`depth`，失败时`points + camera_poses` 反算 `depth`
  - `conf` -> `confidence`
  - `camera_poses` -> `pose`

### 7.6 DA3Adapter

文件：`src/models/da3_adapter.py`

能力：
- 权重加载支持：
  - 本地目录（`DepthAnything3.from_pretrained(local_dir)`）
  - 本地单文件（含 state dict 格式兼容）
  - HF repo id / alias（如 `da3-large`）
- 输入规整：`[C,H,W] / [B,C,H,W] / [B,N,C,H,W]`
- 输出映射：
  - `depth` -> `container.depth`
  - `depth_conf` -> `container.confidence`
  - `intrinsics` -> `container.intrinsics`
  - `ray/rays` -> `container.rays`
  - 若无 ray 输出，基于 intrinsics 反算射线图
  - `points_3d = depth * rays`
- DA3 不直接输出 pose，`container.pose = None`

## 8. 统一输出容器

文件：`src/core/structs.py`

`ModelOutputContainer` 字段：
- `image_name: str`
- `original_shape: tuple[int, int]`
- `depth: Optional[Tensor]`
- `confidence: Optional[Tensor]`
- `points_3d: Optional[Tensor]`
- `rays: Optional[Tensor]`
- `pose: Optional[Tensor]`
- `intrinsics: Optional[Tensor]`
- `input_rgb: Optional[Tensor]`

`to_cpu()` 会把全部 tensor 字段搬到 CPU，供写盘使用。

## 9. 推理引擎

文件：`src/core/engine.py`

关键方法：
- `validate_targets()`: 校验配置请求输出是否被 adapter 支持。
- `_parse_sample()`: 将 dataloader 返回值统一为 `(image_tensor, meta_info)`。
- `run_single()`: 调 adapter 单样本推理。
- `run()`: 主循环。

错误策略：
- 不支持的输出目标：直接 `ValueError` 阻止运行。
- 不合规 sample 结构：在解析阶段抛 `TypeError/KeyError`，尽早失败。

## 10. 输出写盘器

文件：`src/io/writer.py`

按 `output_targets` 控制导出；每个 sample 会创建独立目录，输入与输出保存在同一目录下：

```text
save_dir/
└── sample_xxx/
    ├── input_rgb.png
    ├── depth_map.npy
    ├── depth_map.png
    ├── point_cloud.ply
    ├── camera_pose.txt
    ├── ray_map.npy
    ├── ray_map.exr (可选)
    └── intrinsics.txt
```

保存逻辑：
- `depth_map`
  - 原始 float32：`.npy`
  - 可视化：16bit `.png`（按 1%-99% 分位归一化）
- `point_cloud_ply`
  - 支持 `[H,W,3]` 或 `[N,3]`
  - 使用输入 RGB 对齐写入有色点云（PLY 中包含 `red/green/blue`）
  - 自动过滤 NaN/Inf
  - 导出 ASCII PLY
- `camera_pose` / `intrinsics`
  - 矩阵文本导出
- `ray_map`
  - 总是保存 `.npy`
  - 尝试 `imageio` 导出 `.exr`，失败降级 warning

## 11. 当前可运行性与已知空缺

### 11.1 已实现

- 主流程组装与推理链路
- 模型工厂 + 三种模型 adapter
- 数据工厂机制
- 输出写盘
- 采样策略

### 11.2 尚待实现（局部）

- `src/data/dataset.py`
  - `ImageDataset.__len__`
  - `ImageDataset.__getitem__`

这意味着：
- 若配置 `dataset.name: "image"`，运行会在 `build_dataloader()` 阶段抛出明确错误。
- 若配置 `dataset.name: "vitra"`，可直接使用已实现的 PKL 精简加载逻辑（每个 PKL 首帧）。
- 若配置 `dataset.name: "vitra_full"`，可使用完整的 frame 级索引与加载逻辑。

## 12. 如何运行

### 12.1 环境准备

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果使用本地第三方源码能力，还需要根据各第三方项目 README 补足其依赖（例如 `safetensors`、`huggingface_hub`、`imageio` 等）。

### 12.2 运行命令

```bash
python3 main.py --config configs/base.yaml
python3 main.py --config configs/eval_vggt.yaml
python3 main.py --config configs/eval_pi3.yaml
python3 main.py --config configs/eval_da3.yaml
```

## 13. 扩展指南

### 13.1 新增数据源

目标：添加 `FooDataset`。

步骤：
1. 新建 `src/data/foo_dataset.py`，继承 `BaseDataset` 或 `ImageDataset`。
2. 实现 `__len__` 和 `__getitem__`。
3. 在 `src/data/factory.py` 注册：
   - `"foo": FooDataset`
4. 配置文件设置：
   - `dataset.name: "foo"`

建议输出 sample 结构：
```python
{
  "image_tensor": tensor,
  "meta_info": {
    "name": "image_001.png",
    "shape": (H, W),
    "batch_index": 0,
    "view_index": 0,
  },
}
```

### 13.2 新增模型适配器

目标：添加 `BarAdapter`。

步骤：
1. 新建 `src/models/bar_adapter.py`，继承 `BaseAdapter`。
2. 在文件内部做第三方路径注入（如需）。
3. 实现：
   - `load_model()`
   - `forward()`（返回 `ModelOutputContainer`）
4. 在 `src/models/factory.py` 注册：
   - `"bar": BarAdapter`
5. 在配置中设置 `model.name: "bar"`。

关键要求：
- 正确声明 `supported_targets`。
- 在 `forward()` 中将原始输出映射为统一容器字段。

### 13.3 新增输出类型

目标：添加 `normal_map` 等新目标。

步骤：
1. 扩展 `ModelOutputContainer` 字段（如需要）。
2. 在 `ResultWriter.save()` 中添加新 target 分支。
3. 增加对应 `_save_xxx()`。
4. 在各 adapter 中按需填充该字段。
5. 同步更新配置注释与文档。

### 13.4 调整采样策略

如需分层采样或分布式采样：
- 在 `src/data/sampler.py` 扩展 `SamplingConfig` 和 `build_sample_indices()`。
- 或替换 `main.py` 中 `SampledDatasetLoader` 逻辑。

## 14. 开发规范建议

### 14.1 类型与注释

- 保持完整 Type Hints。
- 公共类与函数保持 docstring。
- 错误信息应明确指出缺失字段/错误形状。

### 14.2 异常策略

- 配置错误、协议错误：尽早抛异常，阻止静默错误。
- 可降级行为（如 EXR 写失败）使用 warning，保留主流程。

### 14.3 与第三方库的边界

- 不修改 `third_party/` 源码，优先在 adapter 层做兼容。
- 避免在全局注入多个第三方包路径。

## 15. 常见问题与排查

### 15.1 报错：Dataset length is not implemented

原因：使用了 `dataset.name: "image"`，而 `ImageDataset` 仍是占位实现。

处理：
- 优先改用 `dataset.name: "vitra"`（已支持 PKL 精简加载）；或
- 若需要 frame 级全量索引，改用 `dataset.name: "vitra_full"`；或
- 实现 `src/data/dataset.py` 的 `__len__` / `__getitem__`。

### 15.2 报错：Unsupported targets for model

原因：配置中的 `output_targets` 包含当前模型不支持的项。

处理：
- 调整配置目标列表，或
- 扩展 adapter 让其支持更多字段并更新 `supported_targets`。

### 15.3 报错：Failed to import modules from third_party

原因：
- third_party 路径不存在
- 第三方依赖未安装

处理：
- 检查目录是否为：
  - `third_party/vggt-main`
  - `third_party/Pi3-main`
  - `third_party/Depth-Anything-3-main/src`
- 按第三方项目 README 补充安装依赖。

### 15.4 CUDA 不可用

行为：adapter 会 warning 并回退 CPU（若请求了 cuda 设备）。

处理：
- 检查 `torch.cuda.is_available()`
- 或在配置中设置 `model.device: "cpu"`

### 15.5 EXR 未生成

行为：`ray_map` 会至少产出 `.npy`，`.exr` 失败仅告警。

处理：安装 `imageio` 及对应 EXR 编码后端。

## 16. 建议的后续工作

建议按优先级推进：

1. 完成 `ImageDataset` 通用实现
- 目录扫描（jpg/png/webp 等）
- 统一预处理与元信息契约
- 与 `VitraDataset` 对齐行为

2. 增加基础测试
- `sampler` 单元测试
- `ResultWriter` 形状与输出测试
- adapter 的“接口契约”测试（mock 模型输出）

3. 增加评估指标模块
- 将推理结果和基准 GT 对齐，输出统计指标

4. 增加并行/批处理能力
- 用 `torch.utils.data.DataLoader` + `batch_size` + `num_workers`

5. 完善日志与可观测性
- 每阶段耗时统计
- 输出文件数量与失败样本统计

## 17. 关键文件索引

- 入口
  - `main.py`
- 核心
  - `src/core/engine.py`
  - `src/core/structs.py`
- 数据
  - `src/data/base.py`
  - `src/data/factory.py`
  - `src/data/dataset.py`
  - `src/data/vitra_dataset_s.py`
  - `src/data/vitra_dataset.py`
  - `src/data/sampler.py`
- 模型
  - `src/models/base.py`
  - `src/models/factory.py`
  - `src/models/vggt_adapter.py`
  - `src/models/pi3_adapter.py`
  - `src/models/da3_adapter.py`
- 输出
  - `src/io/writer.py`
- 配置
  - `configs/base.yaml`
  - `configs/eval_vggt.yaml`
  - `configs/eval_pi3.yaml`
  - `configs/eval_da3.yaml`

---

如果你计划下一步扩展新的数据源，建议先固定数据目录规范（文件组织、标注格式、是否多视角分组），并沿用当前 `meta_info` 标准字段，避免后续 adapter/writer 再返工。
