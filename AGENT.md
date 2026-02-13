# AGENT.md

> 适用范围：本仓库 `eval3d`。
> 目标：指导后续 Agent 在本代码库中稳定、高质量地进行编码、重构、扩展和交付。

---

## 1. 项目使命与边界

本仓库是一个 **3D 视觉模型统一评估框架**，核心能力是：
- 通过配置驱动（YAML）进行推理评估任务编排。
- 统一适配不同模型（当前：VGGT / Pi3 / DA3）。
- 统一适配不同数据源（当前已引入 `DatasetFactory` 与默认 `VitraDataset` 占位）。
- 通过 `output_targets` 列表控制输出文件类型。

### 1.1 当前实现状态（必须认知）

- ✅ 已实现：
  - 模型工厂与适配器：`src/models/*`
  - 数据工厂骨架：`src/data/factory.py`
  - 推理主循环：`src/core/engine.py`
  - 输出写盘：`src/io/writer.py`
  - 入口编排：`main.py`
- ⚠️ 待业务实现：
  - `src/data/dataset.py` 中 `ImageDataset.__len__` / `__getitem__`
  - `src/data/vitra_dataset.py` 目前为空子类

后续 agent 开发时，**不要误判 dataset 已完成**。

---

## 2. 第一原则（Non-Negotiable）

1. **配置优先，禁止硬编码策略**
- 任务行为必须由配置控制，而非散落在代码中。

2. **工厂优先，禁止在入口写 if-else 模型分支**
- 新模型走 `ModelFactory`。
- 新数据源走 `DatasetFactory`。

3. **统一契约优先，禁止跨模块传原始异构字典**
- 模型输出必须收敛到 `ModelOutputContainer`。

4. **第三方代码只读优先**
- `third_party/` 默认视为 vendored 依赖，不要直接修改。
- 兼容逻辑放在 adapter 层完成。

5. **本地路径注入局部化**
- 禁止在 `main.py` 或全局注入 `sys.path`。
- 如需三方导入，只在对应 adapter 文件内处理。

6. **维护文档**
- 可以阅读docs/DEVELOPER_GUIDE.md进行项目理解
- 在进行修改后，需要实时的维护这个文档
---

## 3. 代码规范

### 4.1 通用规范

- Python 版本按仓库实际环境执行（当前命令以 `python3` 为准）。
- 严格 PEP 8。
- 所有公共函数/类必须有 Docstring。
- 新增/修改函数必须带完整 Type Hints。

### 4.2 结构规范

- 不要在一个函数里混合“配置解析 + 业务逻辑 + IO”，应拆分。
- 纯逻辑与副作用（写文件/打印）尽量隔离。
- 复用已有组件，避免重复实现工具函数。

### 4.3 日志规范

- 框架层使用 `logging`，不要用 `print`。
- warning 用于可降级问题；配置/契约错误应抛异常。

### 4.4 异常规范

- 配置不合法：`ValueError` / `KeyError`。
- 类型不匹配：`TypeError`。
- 依赖缺失：`ImportError`。
- 文件缺失：`FileNotFoundError`。

---
## 55. 关键文件索引

- 入口：`main.py`
- 核心：`src/core/engine.py`, `src/core/structs.py`
- 数据：`src/data/base.py`, `src/data/factory.py`, `src/data/dataset.py`, `src/data/vitra_dataset.py`, `src/data/sampler.py`
- 模型：`src/models/base.py`, `src/models/factory.py`, `src/models/vggt_adapter.py`, `src/models/pi3_adapter.py`, `src/models/da3_adapter.py`
- 输出：`src/io/writer.py`
- 配置：`configs/*.yaml`
- 详细开发文档：`docs/DEVELOPER_GUIDE.md`

--- 

如果你是接手的新 Agent，建议先读：
1. `docs/DEVELOPER_GUIDE.md`
2. `main.py`
3. `src/core/engine.py`
4. `src/models/factory.py` + 目标 adapter
5. `src/data/factory.py` + 目标 dataset
