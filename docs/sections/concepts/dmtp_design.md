# DMTP 正交化设计文档：将 DMTP 下沉为 DFlash 家族模型的通用输入 Conditioning 层

> 状态：Design Draft（仅设计讨论，尚未改动代码）
> 适用范围：SpecForge Canonical Draft Training + SGLang Serving 导出契约

---

## 1. 背景与动机

在 SpecForge 当前设计（含 PR #1067）中，`DMTPDraftModel` 作为一个独立的顶层 `architecture`，与 `DFlashDraftModel`、`DFlash2DraftModel`、`DSparkDraftModel`、`DominoDraftModel` 并列。

这一设计在接入 Qwen3.6-27B（本质是 **Native MTP + DFlash2**）时暴露出明显的结构性重复：
- 为了支持 DFlash2 的能力，`DMTPSpec` / `DMTPDraftModel` / `DMTPObjective` 不得不重复引入 `CandidateSelector`、`sublayer_conv`、`output_multiplier`、`final_logit_softcapping`、`selector_warmup/ramp`；
- 为了同时兼容无 selector 的旧 `MTP + DFlash`，又被迫在 `DMTPObjective` 中增加 `validate_model` 拦截和伪造 `LossTerm("selector", 0.0)`；
- 如果后续需要支持 **MTP + DSpark**（带 `MarkovHead` / `AcceptRatePredictor`、`ce_l1`、`confidence` BCE）或 **MTP + Domino**（带 `DominoGRUHead`），继续沿用“一个组合一个 `DMTPxxxDraftModel`”会导致重复代码和组合膨胀。

### 核心洞察

从算法与数据流上看，`DFlash` / `DFlash2` / `DSpark` / `Domino` 区分的是**预测头、loss 形式与解码修正结构**，而 **DMTP 本质上是正交的输入层改造**：

```text
input_ids ─▶ embed_tokens ─▶ [ ★ 可选 DMTP 输入层（T1 + h_MTP 融合）★ ] ─▶ backbone(assembled, target_context) ─▶ 各自的 Head / Loss / Diagnostics
```

因此，更干净的长期架构是将 DMTP 从顶层独立架构下沉为 **DFlash 家族模型共享的可选输入 Conditioning 能力**，让配置直接表达组合：
- `DFlashDraftModel` + `mtp` → **MTP + DFlash**
- `DFlash2DraftModel` + `mtp` → **MTP + DFlash2**
- `DSparkDraftModel` + `mtp` → **MTP + DSpark**
- `DominoDraftModel` + `mtp` → **MTP + Domino**

---

## 2. SpecForge 侧核心架构设计

### 2.1 配置 Schema 设计

#### 2.1.1 统一的 `MTPConditioningSpec`

将与 DMTP 相关的结构配置收敛为一个不可变节点 `MTPConditioningSpec`（复用现有 `MTPFeatureSpec` 的校验规则）：

```python
@dataclass(frozen=True, kw_only=True)
class MTPConditioningSpec:
    """External native-MTP T1 conditioning attached to a block-parallel draft."""

    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ("mtp_hidden_states",)

    hidden_size: int
    conditioning: Literal["replace", "residual_lowrank", "residual_fusion"]
    residual_rank: int | None
    residual_eps: float | None
    drop_anchor: bool
```

约束：
- `residual_rank` 与 `residual_eps` 仅在 `conditioning == "residual_lowrank"` 时必填，其余模式必须为 `None`（消除静默失效字段）。
- `t1_input_slot`、`known_prefix_tokens`、`input_offset`、`min_anchor`、`anchor_span` 等几何参数全部由 `protocol` 统一派生，不作为冗余配置字段持久化。
- `REQUIRED_INPUTS` 静态声明该输入层所需的外部张量依赖，供训练输入规划阶段做声明式并集。

#### 2.1.2 挂载位置

在四个 DFlash 家族的 `ArchitectureSpec`（`DFlashSpec`、`DFlash2Spec`、`DSparkSpec`、`DominoSpec`）中增加统一可选字段：

```python
mtp: MTPConditioningSpec | None = None
```

- **不放入 `DraftConfig.extensions`**：SpecForge 现有 `DraftConfig.extensions` 语义是“第三方扩展包名列表”（供 `codec/v1.py` 校验外部包依赖），不应混用。
- **不挂载到非 block 架构**（`Eagle3Spec`、`PEagleSpec`、`MTPSpec`）：从 schema 层面直接杜绝非法组合，零防御性拦截代码。
- **向后兼容**：默认 `mtp: null` 时，现有 `DFlash` / `DFlash2` / `DSpark` / `Domino` 模型的行为、`state_dict` key、checkpoint 与 golden 完全不变。

---

### 2.2 Block 对齐与数学契约（核心难点）

不同基础模型的 `label_offset` 与序列修正头语义不同，必须用统一派生协议（`EffectiveBlockProtocol`）收口，禁止在 Objective / Model 内部散落 `if spec.mtp is not None:` 的手工偏移计算。

#### 统一派生契约接口

每个支持 `mtp` 的 `ArchitectureSpec.protocol` 作为 **Block 几何与锚点合法性的单一事实来源（SSOT）**，提供一致的只读属性：
- **块布局与标签对齐**：
  - `num_model_slots`（`= block_size`）
  - `input_offset`（slot 0 相对 anchor `a` 的偏移）
  - `label_offset`（slot 0 标签相对 anchor `a` 的偏移）
  - `context_end_offset`（相对 slot 0 的 target context 截断偏移，恒满足 `input_offset + context_end_offset == 0`，即 context 严格停在 anchor `a` 之前）
  - `known_prefix_tokens`（块头无需 mask 的已知 token 数）
  - `t1_input_slot`（`mtp` 启用时注入 `h_MTP` 的槽位索引；未启用时为 `None`）
  - `prediction_positions`（参与监督和候选生成的槽位元组）
  - `num_external_candidates`（无 MTP 为 `0`，有 MTP 为 `1`）
  - `verify_window`（`= 1 + num_draft_tokens + num_external_candidates`）
- **锚点合法性与样本过滤几何（从 `TrainingRequirements` 归位至此）**：
  - `min_anchor`：最小合法 anchor 索引；无 MTP 为 `0`，有 MTP 为 `1`（排除 row 0 的 zero-padded `h_MTP`）。
  - `anchor_span`：统一由几何公式 `label_offset + prediction_positions[0] + 1` 精确派生，表示从 anchor `a` 到首个监督目标所需的最小窗口长度（非 MTP 恒为 `2`，有 MTP 的两种布局恒为 `3`）。
  - `minimum_loss_tokens`：等于 `anchor_span`（非 block 架构如 `Eagle3` / `MTP` 的统一默认协议返回 `1`）。
  - `sample_filter`：基于 `(min_anchor, anchor_span)` 派生的纯过滤函数（`(0, 2)` 对应 `has_consecutive_supervised_tokens`，`(1, 3)` 对应 `has_dmtp_supervised_tokens`；非 block 架构为 `None`）。

#### 四种模型 × 两种布局的精确对齐表

| 基础模型 | 无 MTP `(in_off, lbl_off, pred_pos)`<br>`(min_anchor, span)` | 有 MTP · Dropped `[T1, MASK...]`<br>`(min_anchor, span)` | 有 MTP · Dual `[A, T1, MASK...]`<br>`(min_anchor, span)` | 特殊约束 / 风险点 |
|---|---|---|---|---|
| **DFlash** | `(0, 0, 1..B-1)`<br>`(0, 2)` | `(1, 1, 1..B-1)`<br>`t1_slot=0, prefix=1, B>=2` · `(1, 3)` | `(0, 0, 2..B-1)`<br>`t1_slot=1, prefix=2, B>=3` · `(1, 3)` | 标准原地预测，无额外头 |
| **DFlash2** | `(0, 0, 1..B-1)`<br>`(0, 2)` | `(1, 1, 1..B-1)`<br>`t1_slot=0, prefix=1, B>=2` · `(1, 3)` | `(0, 0, 2..B-1)`<br>`t1_slot=1, prefix=2, B>=3` · `(1, 3)` | `CandidateSelector.greedy_path` 的初始 `anchor_token_ids` 取 `prediction_start - 1`（即 `T1`） |
| **DSpark** | `(0, 1, 0..B-1)`<br>`(0, 2)` | `(1, 2, 0..B-1)`<br>`t1_slot=0, prefix=1, B>=2` · `(1, 3)` | `(0, 1, 1..B-1)`<br>`t1_slot=1, prefix=2, B>=3` · `(1, 3)` | **重点注意**：`MarkovHead`（`rnn`/`gated`）沿槽位递推，dual-anchor 时 `slot 0 (A)` 不应参与递推，必须仅在 `prediction_positions` 上切片执行 Markov 与 Confidence；**或者明确规定 DSpark+MTP 仅支持 `drop_anchor=True`**（此时全块 `0..B-1` 恰好全为预测位，最干净） |
| **Domino** (`shift_label=False`) | `(0, 0, 1..B-1)`<br>`(0, 2)` | `(1, 1, 1..B-1)`<br>`(1, 3)` | `(0, 0, 2..B-1)`<br>`(1, 3)` | `DominoSuffixProjection` 与 `DominoGRUHead` 依赖 `pure_draft_prefix_len` 切片；dual-anchor 下需对齐非预测前缀长度与 GRU 初始状态 |
| **Domino** (`shift_label=True`) | `(0, 1, 0..B-1)`<br>`(0, 2)` | `(1, 2, 0..B-1)`<br>`(1, 3)` | `(0, 1, 1..B-1)`<br>`(1, 3)` | 同上，且需验证 `predecessors` 与 `shift_label` 在 `slot 0` 跳过时的对齐 |

---

### 2.3 模型层统一注入 helper

在 `specforge/modeling/draft/models/token_feature_fusion.py` 提供两个薄 helper，供四个模型共用：

1. `build_mtp_conditioner(draft: DraftConfig, mtp: MTPConditioningSpec | None, *, device, dtype) -> nn.Module | None`
   - `mtp is None` 时返回 `None`（模型中 `self.mtp_fusion = None`，**零多余参数，不污染 `state_dict`**，完全兼容既有非 DMTP checkpoint）。
   - `conditioning == "residual_lowrank"` → `LowRankMTPResidualConditioner`（零初始化 `up`）。
   - `conditioning in ("replace", "residual_fusion")` → `NormalizedTokenFeatureFusion(residual=...)`（`residual_fusion` 零初始化 `fc`）。

2. `apply_mtp_conditioning(embeddings, mtp_fusion, mtp_features, *, slots, t1_slot, block_keep_mask)`
   - 在 `embed_tokens(input_ids)` 之后、`self.backbone(...)` 之前调用。
   - **严格契约校验（不静默忽略）**：
     - `mtp_fusion is not None` 且 `mtp_features is None` → 立刻抛出 `ValueError`；
     - `mtp_fusion is None` 且 `mtp_features is not None` → 立刻抛出 `ValueError`。
   - 保持 `mtp_features.masked_fill(~block_keep_mask[..., None], 0)` 以防止 padded block 中的 NaN 污染梯度。

四个模型的 `forward` 统一增加可选关键字参数：
```python
*, mtp_features: Tensor | None = None, block_keep_mask: Tensor | None = None
```

---

### 2.4 保持 `TrainingRequirements` 纯静态的职责分层（架构关键点）

在 SpecForge 现有 `specforge/algorithms/objectives/registry.py` 中，`TrainingRequirements`、`inputs`、`trains` 都静态挂在 `@register_protocol` 上。

开启 DMTP 后，如果沿用旧职责划分，会迫使 `resolve_objective` 接收 `draft_config` 并动态 `replace(TrainingRequirements)`，破坏 registry 的静态不变性。仔细审视后会发现：开启 MTP 时真正发生变化的 4 个 `TrainingRequirements` 字段（`min_anchor`、`anchor_span`、`minimum_loss_tokens`、`loss_mask_filter`）**本质上都是块/锚点几何约束，而非训练执行策略**——其余执行策略字段（`capture_method`、`reduction`、`dataloader_workers`、`liger_by_default`、`attention_backends`、`supports_sequence_parallel`）在开启 MTP 后全部不变。

因此采用**职责归位方案**：将几何与样本合法性约束下沉回 `DraftConfig.spec_config.protocol`（即 2.2 节的 `EffectiveBlockProtocol`），使 `TrainingRequirements` 与 `trains` **保持 100% 纯静态**。

#### 6 项训练契约的归属与静态性总览

| 契约项 | 新归属位置 | 静态 / 派生方式 | `spec.mtp is None` | `spec.mtp is not None` | 主要消费方 |
|---|---|---|---|---|---|
| `TrainingRequirements` 其余字段 | `@register_protocol` | **100% 纯静态**（永不 `replace()`） | 不变 | 不变 | `registry.py`、`canonical.py`、`composition.py` |
| `entry.trains` | `@register_protocol` | **100% 纯静态**（与 DSpark 静态列可选 `markov_head` 一致） | 静态包含可选 `"mtp_fusion"` | 静态包含可选 `"mtp_fusion"` | `registry.py` / trainable 校验 |
| `min_anchor` | `spec_config.protocol` | 由 `mtp` 存在性派生 | `0` | `1` | `inputs.py`（`prepare_anchor_capacity`、`host_anchor_inputs`） |
| `anchor_span` | `spec_config.protocol` | `label_offset + pred_pos[0] + 1` | `2` | `3` | `inputs.py`、`prepare_blocks` |
| `minimum_loss_tokens` | `spec_config.protocol` | 等于 `anchor_span`（非 block 为 `1`） | `2` | `3` | `composition.py`、`prepare_hidden_states.py` |
| `sample_filter` | `spec_config.protocol` | 由 `(min_anchor, anchor_span)` 派生 | `has_consecutive_supervised_tokens` | `has_dmtp_supervised_tokens` | `composition.py`、`prepare_hidden_states.py` |
| 外部特征 `inputs` | `entry.inputs` ∪ `MTPConditioningSpec.REQUIRED_INPUTS` | **声明式并集**（与现有 `loss_configuration` / `teacher_metrics` 派生 `target_last_hidden_states` 一致） | 原 `entry.inputs` | 并入 `"mtp_hidden_states"` | `canonical.py`（capture layout）、`prepare_hidden_states.py` |

#### 具体代码落点与简化收益

1. **`specforge/algorithms/objectives/registry.py`（保持纯静态）**
   - 从 `TrainingRequirements` 中移出 `min_anchor`、`anchor_span`、`minimum_loss_tokens`、`loss_mask_filter`，`TrainingRequirements` 仅保留训练执行策略（`capture_method`、`reduction`、`dataloader_workers`、`liger_by_default`、`attention_backends`、`supports_sequence_parallel` 等）。
   - 在 `dflash` / `dflash2` / `dspark` / `domino` 的 `trains` 中静态加入可选模块 `"mtp_fusion"`。
   - **`resolve_objective` 不再需要为了改写 `TrainingRequirements` 而耦合 `draft_config`**。
2. **`specforge/algorithms/objectives/inputs.py` & `base.py`（消除胶水透传）**
   - `prepare_anchor_capacity(batch, config)` 本身已经接收 `DraftConfig` 参数，直接从 `config.spec_config.protocol` 读取 `min_anchor` 与 `anchor_span`；
   - `ObjectiveModel.host_inputs` 无需再从 `self._training` 手工读取并透传 `min_anchor` / `anchor_span`。
3. **`specforge/application/composition.py` & `scripts/prepare_hidden_states.py`**
   - 统一通过 `draft_config.spec_config.protocol`（或统一辅助函数 `sample_requirements(draft_config)`，非 block 架构返回 `(minimum_loss_tokens=1, sample_filter=None)`）获取数据集过滤参数，不再从 `ObjectiveEntry.training` 读取几何过滤条件。
4. **`specforge/training/canonical.py`（声明式输入合并）**
   - 在组装训练所需输入 key 集合时，与 `entry.inputs`、`loss_configuration` / `teacher_metrics` 派生输入一起，并入 `mtp_spec.REQUIRED_INPUTS`（即 `"mtp_hidden_states"`）；
   - `canonical.py` 沿用现有逻辑：只要 `"mtp_hidden_states" in keys`，即自动开启 `OfflineCaptureLayout` / `ServerCaptureLayout` 的 `mtp_hidden_feature`。

---

### 2.5 Capture 链路复用（零新增开发量）

PR #1067 已经完成的 SGLang 原生 `--enable-return-mtp-hidden-states` 捕获链路天然与 `capture_method` 正交：
- `DFlash + MTP` / `DFlash2 + MTP` / `Domino + MTP`：`capture_method="dflash"`，采集 `aux + mtp_hidden`（开启 teacher loss/metrics 时额外采 `last_hidden`）。
- `DSpark + MTP`：`capture_method="dspark"`，采集 `aux + last_hidden + mtp_hidden`。
- `ServerCaptureContract`、`validate_mtp_hidden_size`、`launch_plan`（自动注入 `--enable-return-mtp-hidden-states` 并校验 `--disable-radix-cache` 与 `MTPHiddenCapturer`）、`SGLangServerCaptureAdapter`、`OfflineCaptureClient` 全部**开箱即用**。

---

### 2.6 Diagnostics 与指标命名

- **`DFlash` / `DFlash2`**：复用已参数化的 `block_diagnostics`：
  - 未开启 MTP：`metric_prefix="dflash"`, `selector_prefix="dflash2"`, `length_tag=""`, `walk_step=1`, `prediction_start=1`（完全保持既有 golden 兼容）；
  - 开启 MTP：`metric_prefix="dmtp"`, `selector_prefix="dmtp"`, `length_tag="t1_conditioned_"`, `walk_step=2`, `prediction_start=protocol.known_prefix_tokens`。
- **`DSpark` / `Domino`**：各自的 `prediction_diagnostics(..., measure)` 需要透传 `step_offset = 2 if has_mtp else 1` 并在开启 MTP 时区分 accepted length 指标命名，避免漏算外部 `T1` 或与非 DMTP 实验混淆。

---

## 3. SGLang Serving 导出契约设计

### 3.1 为什么通过导出 `config.json` 字段标识 DMTP 对 SGLang 合理

SGLang 当前对 DFlash 家族的加载机制本来就是 **Architecture 粗分 + `dflash_config` 字段细分**（例如 Domino 复用 `DFlashDraftModel` 并靠 `dflash_config.projector_type="domino"` 识别，DFlash2 靠 `selector_rank` / `conv_kernel_size` 识别）。

将 DMTP 信息以**显式结构化字段**写入导出后的 `config.json`，配合 safetensors 中的 `mtp_fusion.*` 权重，对 SGLang 侧是合理的——**前提是严格遵守以下原则**：

1. **只读 `config.json` 判定，绝不靠扫权重 key 判定**
   - SGLang 在加载权重之前（`ServerArgs` / `ModelConfig` 初始化阶段）就需要知道模型是否为 DMTP，因为 DMTP 需要：
     - 加载 target 自带的 native MTP predictor（共享 `embed_tokens` / `lm_head`）；
     - 规划独立的 MTP KV Pool 显存预算；
     - 实例化两阶段串行的 DMTP SpecWorker（`MTP -> DFlash/DSpark`）。
   - 写在 `config.json` 中即可在零权重 IO 阶段完成全部拓扑和显存决策。

2. **建议的导出 `config.json` 字段规范**（放在 `dflash_config` 内或顶层 `mtp_config`，推荐独立子对象 `mtp_config` 避免平铺污染 `dflash_config`）：

```json
{
  "architectures": ["DFlash2DraftModel"],
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [1, 16, 31, 46, 61],
    "mask_token_id": 248070,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16
  },
  "mtp_config": {
    "hidden_size": 5120,
    "conditioning": "residual_lowrank",
    "residual_rank": 256,
    "residual_eps": 1e-06,
    "drop_anchor": false
  }
}
```

- 未启用 DMTP 的导出 checkpoint **完全省略 `mtp_config`**，与现有 SGLang 100% 二进制兼容。
- 权重命名：`mtp_fusion.down.weight` / `mtp_fusion.up.weight`（`residual_lowrank`）或 `mtp_fusion.pre_fc_norm_embedding.weight` / `mtp_fusion.pre_fc_norm_hidden.weight` / `mtp_fusion.fc.weight`（`replace` / `residual_fusion`）。

3. **版本兼容与 Fail-fast 门控**
   - **老版本 SGLang 风险**：如果用户拿带有 `mtp_config` 的 `DFlash2DraftModel` checkpoint 去跑不支持 DMTP 的老版本 SGLang，SGLang 若忽略未知 config 字段，必须依赖权重加载阶段的 strict unexpected-keys 检查（拒绝多余的 `mtp_fusion.*` 权重）来 fail-fast，避免静默丢弃 `mtp_fusion` 导致精度异常。
   - **SpecForge 导出门控**：在 `specforge/checkpoint/formats/sglang/converters.py` 中，仅对上游 SGLang 已经合入并验证过的 `(architecture, mtp)` 组合放行 `specforge export --format sglang`；未适配组合（例如 `DominoDraftModel + mtp`）在导出阶段直接报错提示。

---

## 4. 现有 `DMTPDraftModel` 的迁移策略

由于 `DMTPDraftModel` 在 `origin/main` 上已经存在，落地前需与维护者明确其去留：

| 方案 | 做法 | 优缺点 |
|---|---|---|
| **方案 A：直接移除 `DMTPDraftModel`（推荐）** | 删除 `DMTPSpec` / `DMTPDraftModel` / `DMTPObjective` 及对应 canonical fixture，所有 DMTP 训练统一通过 `DFlashDraftModel` / `DFlash2DraftModel` / `DSparkDraftModel` + `mtp` 配置 | 最干净，单一事实来源；前提是 `main` 尚未对外发布基于 `DMTPDraftModel` 的 serving checkpoint（目前确实尚未开放 SGLang export） |
| **方案 B：保留 `DMTPDraftModel` 作为兼容壳** | 长期并存两套写法 | 维护成本翻倍，测试矩阵和文档都会分裂，不推荐 |

---

## 5. 风险、边界问题与待决策项（Open Questions）

在动手写代码之前，建议先敲定以下 4 个问题：

1. **维护者对 Schema v1 演进的偏好**
   - 是否接受在 `DFlashSpec`、`DFlash2Spec`、`DSparkSpec`、`DominoSpec` 上新增可选 `mtp` 字段并淘汰 `DMTPDraftModel`？（需要与 canonical 架构维护者先对齐，避免大幅返工。）
2. **`DSpark + MTP` 的 block 布局约定**
   - `DSpark` 原生是全槽预测（`DraftOnlyBlockSpec`）。与 MTP 结合时，是否明确限定为 `drop_anchor=True`（`[T1, MASK...]`，全块 `0..B-1` 预测 `T2..T_{B+1}`），从而让 `MarkovHead` 与 `AcceptRatePredictor` 零特判复用？还是也必须支持 `drop_anchor=False`（需要给 Markov/Confidence 加槽位切片）？
3. **SGLang 侧 `config.json` 字段协议**
   - 结合 SGLang PR #50270，确认 SGLang 侧更偏好把 DMTP 字段放在顶层 `mtp_config` 还是平铺进 `dflash_config`，以及 SGLang 侧对未知 `mtp_fusion.*` 权重是否保证 strict fail-fast。
4. **指标命名规范**
   - 开启 MTP 后，`DFlash` / `DFlash2` / `DSpark` / `Domino` 的指标前缀是统一用 `dmtp/*`，还是按组合命名为 `dflash_dmtp/*` / `dspark_dmtp/*`？

---

## 6. 建议的推进节奏

1. **阶段 0（当前）**：先合入 PR #1067（打通 SGLang 原生 `--enable-return-mtp-hidden-states` capture 链路 + 跑通 Qwen3.6-27B 训练验证），不要在 PR #1067 中混入顶层 `DraftModel` 体系重构。
2. **阶段 1（设计对齐）**：基于本文档与 SpecForge / SGLang 维护者对齐上述 4 个 Open Questions（特别是 `DMTPDraftModel` 去留与 SGLang `mtp_config` 导出格式）。
3. **阶段 2（重构 PR — SpecForge 侧）**：
   - 抽取 `MTPConditioningSpec`（含静态 `REQUIRED_INPUTS`）、`EffectiveBlockProtocol` 与 `build_mtp_conditioner` / `apply_mtp_conditioning`；
   - 将 `min_anchor` / `anchor_span` / `minimum_loss_tokens` / `sample_filter` 从 `TrainingRequirements` 归位至 `BlockProtocol`，保持 `TrainingRequirements` 与 `trains` 100% 纯静态，并在输入规划阶段按并集合并 `MTPConditioningSpec.REQUIRED_INPUTS`；
   - 优先接入 `DFlashDraftModel`、`DFlash2DraftModel`、`DSparkDraftModel`（视需求接入 `DominoDraftModel`），迁移 `qwen3.6-27b-dmtp.yaml` preset；
   - 验证：所有非 DMTP 模型的 `state_dict` / objective goldens / metric goldens 保持 **bitwise 一致**；补齐 `DFlash2+MTP` 和 `DSpark+MTP` 的单测、chunked/Liger parity 与 capture 闭环测试。
4. **阶段 3（导出与 Serving 对接）**：待 SGLang 侧合入 DMTP serving（支持读 `mtp_config`）后，在 `specforge/checkpoint/formats/sglang/converters.py` 放开对应组合的导出与端到端兼容性测试。
