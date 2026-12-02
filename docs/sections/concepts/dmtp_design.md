# DMTP 正交化设计文档：DFlash / DFlash2 / DSpark / Domino 全家族统一架构（含 Dropped & Dual）

> **状态**：Finalized Design（定稿，面向 SpecForge `origin/main` `62b40265`）
> **交互式可视化**：[dmtp_design_visual.html](./dmtp_design_visual.html)
> **适用范围**：SpecForge Canonical Draft Training（GPU / FSDP2 / Disaggregated Capture），不涵盖 TPU 插件与 SGLang DMTP Serving 推理实现
> **兼容性承诺**：`spec_config.mtp = null` 时，现有 `DFlash` / `DFlash2` / `DSpark` / `Domino` 的训练、Canonical Checkpoint 与 `--format sglang` 导出保持 **100% 向后兼容、零回归**

---

## 1. 核心架构思想：用单一协议原语消除全部模型特判

将 DMTP 从独立顶层 `DMTPDraftModel` 下沉为 **`DFlash`、`DFlash2`、`DSpark`、`Domino` 共享的正交输入 Conditioning 层**，并同时支持 **`Dropped`（`drop_anchor=True`）** 与 **`Dual`（`drop_anchor=False`）** 两种布局。

为了避免接入 4 个模型 × 2 种布局后在代码里出现大量 `if spec.mtp` / `if shift_label` / `if not drop_anchor` 分支，整个架构只依赖 **`BlockProtocol` 上的 3 个统一几何原语**：

1. **`prediction_start = known_prefix_tokens - base.label_offset`**：
   - 前导 `[0 .. prediction_start - 1]` 是不参与预测的已知槽位；
   - `[prediction_start .. B - 1]` 是连续的监督预测区域（`prediction_slice`）。
2. **`candidate_positions = range(prediction_start, B - tail_unused)`**（`candidate_slice`）：
   - 对 `DFlash` / `DFlash2` / `DSpark` / `Domino(shift=False)`，`tail_unused = 0`；
   - 对 `Domino(shift=True)`，`tail_unused = 1`（末槽参与训练但不作为候选输出）。
3. **`anchor_span = label_offset + prediction_start + 1`**（无 MTP 恒为 `2` 即 `[A, T1]`，有 MTP 恒为 `3` 即 `[A, T1, T2]`）与 **`min_anchor`**（无 MTP 为 `0`，有 MTP 为 `1`）。

> **架构收益**：所有 4 个模型的 `project()`、`Objective.__call__()` 和 `diagnostics` **零 `if spec.mtp` 分支**；未来接入第 5 个 Block-parallel 模型只需约 10 行声明式代码。

---

## 2. SpecForge 侧核心设计

### 2.1 配置 Schema：`MTPConditioningSpec`

位于纯配置层 `specforge/config/draft/architecture/`（零 `data` / `training` 依赖）：

```python
VALID_MTP_CONDITIONING_MODES = ("replace", "residual_lowrank", "residual_fusion")


@dataclass(frozen=True, kw_only=True)
class MTPConditioningSpec:
    """External native-MTP T1 conditioning attached to a block-parallel draft."""

    REQUIRED_INPUTS: ClassVar[tuple[str, ...]] = ("mtp_hidden_states",)

    hidden_size: int
    conditioning: str
    residual_rank: int | None
    residual_eps: float | None
    drop_anchor: bool
```

约束规则：
- `conditioning` 用 `str` + `__post_init__` 校验（对齐 `codec/nodes.py`）；`residual_rank` / `residual_eps` 仅 `conditioning == "residual_lowrank"` 时必填，其余模式必须为 `None`。
- **统一坐标系原点为 anchor `a`**：不保留相对 `T1` 的 `token_offset = -1`；`batch["mtp_hidden_states"]` 直接按 `anchors`（索引 `a`）gather。
- 在 `DFlashSpec`、`DFlash2Spec`、`DSparkSpec`、`DominoSpec` 上显式新增字段 `mtp: MTPConditioningSpec | None`：
  - `__post_init__` 立即触发 `_ = self.protocol`（校验 `len(candidate_positions) >= 1`；`DominoSpec` 校验 `self.suffix_start < self.protocol.num_model_slots`）；
  - `validate_target(target)` 在 `self.mtp is not None` 时立即校验 `self.mtp.hidden_size == int(target["hidden_size"])`；
  - `codec/v1.py:parse_draft` 通过检查 `"mtp" in {f.name for f in dataclasses.fields(architecture_spec(arch).schema)}` 自动补齐 YAML 省略的 `spec_config.mtp -> None`；
  - **保持 `decode_config` 严格 schema 契约不松弛**，同步更新 `scripts/legacy_checkpoint/codec/{dflash,dspark,domino}.py` 显式传 `mtp=None`；存量非-MTP Canonical checkpoint 做 `weights_from` 热启动前经 `scripts/convert_canonical_checkpoint.py` 显式补齐 `"mtp": null`。

---

### 2.2 4 模型 × 3 模式精确对齐表（`spec.protocol` 唯一事实来源）

- `spec.block` 保持原持久化类型（`AnchoredBlockSpec` / `DraftOnlyBlockSpec` / `DominoBlockSpec`），**仅 `codec/v1.py` 访问 `spec.block`**；其余所有模型、Objective、输入与诊断代码一律只读 `spec.protocol`。
- `MTPBlockProtocol` 继承 `BlockProtocol`，自动复用 `verify_window = 1 + num_draft_tokens + num_external_candidates` 与 `candidate_positions`。

| 模型 `(base.label_offset, tail_unused)` | 无 MTP (`None`) | MTP · Dropped (`drop_anchor=True`) | MTP · Dual (`drop_anchor=False`) | 投影头消费方式（零 `if mtp`） |
|---|---|---|---|---|
| **DFlash** `(0, 0)` | `in=0, lbl=0, start=1, span=2, B≥2` | `in=1, lbl=1, start=1, span=3, B≥2` | `in=0, lbl=0, start=2, span=3, B≥3` | 原地预测 `slots[start:]` |
| **DFlash2** `(0, 0)` | `in=0, lbl=0, start=1, span=2, B≥2` | `in=1, lbl=1, start=1, span=3, B≥2` | `in=0, lbl=0, start=2, span=3, B≥3` | `CandidateSelector` 初始 anchor 取 `start - 1`；`accepted_draft_tokens` 自动消费 `candidate_positions` |
| **DSpark** `(1, 0)` | `in=0, lbl=1, start=0, span=2, B≥2` | `in=1, lbl=2, start=0, span=3, B≥2` | `in=0, lbl=1, start=1, span=3, B≥2` | `project()` 切 `states[..., start:, :]` 进 `MarkovHead` / `ConfHead`；Dual 时自动避开 `slot 0`，None/Dropped 时 `start=0` 零拷贝直通 |
| **Domino (shift=False)** `(0, 0)` | `in=0, lbl=0, start=1, span=2, B≥2` | `in=1, lbl=1, start=1, span=3, B≥2` | `in=0, lbl=0, start=2, span=3, B≥3` | `GRU prefix = previous[..., start:, :]`；`suffix_start = pure_draft_prefix_len + start` |
| **Domino (shift=True)** `(1, 1)` | `in=0, lbl=1, start=0, cand=0..B-2, span=2` | `in=1, lbl=2, start=0, cand=0..B-2, span=3` | `in=0, lbl=1, start=1, cand=1..B-2, span=3, B≥3` | 同上；评估 walk 统一读 `protocol.candidate_slice`，彻底移除 `if spec.block.shift_label` |

---

### 2.3 模型层、投影层与输入层收口

1. **共享 Conditioning 与叶子级 `_ZeroLinear`**（`token_feature_fusion.py`）：
   - `LowRankMTPResidualConditioner.up` 与 `NormalizedTokenFeatureFusion(residual=True).fc` 使用 `_ZeroLinear(nn.Linear)` 叶子子类实现 `reset_draft_parameters()`（`transformers.initialization.zeros_`），确保 FSDP2 `device="meta" -> to_empty() -> apply(_initialize_weights)` 后序遍历及 `from_pretrained` 部分加载下全部 100% 行为一致。
   - `apply_mtp_conditioning(embeddings, mtp_fusion, mtp_features, *, slots, t1_slot)`：两者均为 `None` 时直接 `return embeddings`（不加 `len % slots == 0` 校验，保护非整块长度测试）；一方为空一方非空立即抛 `ValueError`；不引入 `block_keep_mask` 或防 NaN `torch.where`。
   - 4 个模型 `forward` 统一只增关键字参数 `*, mtp_features: Tensor | None = None`。
2. **`DSparkDraftModel.project()` 零分支支持 Dual**：
   - 读取 `start = spec.protocol.prediction_start`（`0` 或 `1`），仅对 `[..., start:, :]` 执行 `markov_head.apply_block_logits`（含 `Vanilla` / `Gated` / `RNNMarkovHead`）与 `confidence_head`，`slot 0` 在 Dual 下保持原 `base_logits`（`weight=0`）且绝不污染 RNN 递推初态。
3. **`DominoDraftModel.project_parts()` & `DominoSpec.suffix_start` 零分支支持 Dropped & Dual**：
   - `DominoSpec.suffix_start` 改为 `self.pure_draft_prefix_len + self.protocol.prediction_start`；
   - `project_parts()` 将 `prefix = previous if spec.block.shift_label else previous[..., 1:, :]` 收敛为单行 `prefix = previous[..., spec.protocol.prediction_start :, :]`；
   - `DominoSuffixProjection` 无需改动。
4. **统一锚点采样与 `prepare_blocks`**（`inputs.py` / `batch_shapes.py` / `loss_mask.py`）：
   - 纯函数 `valid_anchors(supervised, *, min_anchor=0, anchor_span=2)` 入口校验 `L >= min_anchor + anchor_span`，返回 `[B, L - anchor_span + 1]` 并将 `[:, :min_anchor]` 置 `False`，统一喂给 `prepare_blocks`、`host_anchor_inputs`（保住 `mtp=None` 时 PCG64 逐位一致）和 `batch_shapes.anchor_capacity(valid_anchors)`。
   - `has_valid_anchor(loss_mask, *, min_anchor, anchor_span)` 直接检查切片 `loss_mask[min_anchor:]` 中是否存在连续 `anchor_span` 个 `1`（堵住 `[1, 1, 1, 0, 0]` 盲区）。
   - `prepare_blocks` 自动从 `config.spec_config.protocol` 读取全部偏移与几何参数，同步清理 `DominoObjective` 手工传 `label_offset`；当 `spec.mtp is not None` 时直接索引 `batch["mtp_hidden_states"]`（严禁 `.get()`）并 `.masked_fill(~keep[..., None], 0)`。

---

### 2.4 纯静态注册表与 `ProgramSpec` / `DataParallelRunner` 契约

- 全局 `_PROTOCOLS` 与 `TrainingRequirements` 100% 保持静态：`trains` 在 `dflash`、`dflash2`、`dspark`、`domino` 四个协议上静态追加 `"mtp_fusion"`（不污染 `DSpine` 共享的 `COMMON_MODULES`）。
- `ResolvedObjective.required_inputs(draft)` 做 `entry.inputs ∪ mtp.REQUIRED_INPUTS` 声明式并集；`sample_requirements(draft)` 优先尊重静态覆盖，否则按 `protocol = draft.spec_config.protocol` 分支（`protocol is not None` 时按 `(min_anchor, anchor_span)` 派生，`protocol is None` 时仅用静态值，不写 `hasattr`）。
- `build_objective_model(draft_model, ...)` 用 `replace(entry, inputs=resolved.required_inputs(draft_model.config.draft))` 绑定到实例级 `ObjectiveModel.registration`，打通 `program_spec(model)` 与 `DataParallelRunner._forward` 校验；`scripts/prepare_hidden_states.py` 经 `resolve_offline_capture -> resolve_run` 自动复用。

---

### 2.5 Diagnostics 统一规范

- 保留各模型原生前缀（`dflash/*`、`dflash2/*`、`dspark/*`、`domino/*`），仅在含外部 `T1` 的接受长度指标上加 `t1_conditioned_*` 标签，`step_offset = 1 + protocol.num_external_candidates`（无 MTP 为 `1`，有 MTP 为 `2`）。
- `DFlash` / `DFlash2` 逐位置指标 `position_1..K` 从 `prediction_start` 起算重编号；`DSpark` `measure` 与 `Domino` `prediction_diagnostics` 统一按 `protocol.prediction_slice` / `protocol.candidate_slice` 切片（保证 `DSpark + Dual` 的 `tau_probabilistic` 累乘不被 `slot 0` 清零，`Domino` 去除 `if shift_label` 切片硬编码）。

---

## 3. 训练与 SGLang Serving 导出边界 & 迁移策略

1. **直接移除旧 `DMTPDraftModel` / `DMTPObjective` / `ExternalFirstBlockSpec`**，避免双轨并行。
2. **本阶段聚焦训练与 Canonical 格式**：
   - `spec_config.mtp is None`：现有 4 个模型的训练、Canonical 读写与 `--format sglang` 导出 **100% 兼容不变**；
   - `spec_config.mtp is not None`：完整支持训练与 `--format hf` Canonical 保存/重载；在 `converters.py:context(config)` 中用 `require(config.spec_config.mtp is None, ...)` 显式拦截 `--format sglang` 导出。
3. **未来 SGLang Serving 演进**：待上游 SGLang 官方适配 DMTP 后，沿用基础 `architectures` + 顶层 `"mtp_config"`（参照 Domino `DFlashDraftModel` + `projector_type` 模式）放开导出，不背未适配前老版本 SGLang 的兼容包袱。

---

## 4. 实施红线与必测矩阵

- **4 条红线**：① `apply_mtp_conditioning` 非 MTP 快路径零侵入（不加 `len % slots == 0`）；② `prepare_blocks` 严禁 `batch.get("mtp_hidden_states")`，`forward` 不引入 `block_keep_mask`；③ `decode_config` 保持严格 schema，`__post_init__` 立即校验 `_ = self.protocol` 与 `validate_target`；④ 严守 `test_training_boundaries.py` 与 `test_package_architecture.py` 模块依赖方向。
- **核心测试覆盖**：非 DMTP 4 模型 bitwise 零回归（含 `--format sglang`）；4 模型 × Dropped/Dual（含 `Domino shift=True/False`）几何、前反向、`MarkovHead(Vanilla/Gated/RNN)` 零污染、`DominoGRUHead` 前缀对齐、`accepted_draft_tokens`；`host_anchor_inputs` 确定性与 `[1,1,1,0,0]` / `L<4` 边界；FSDP2 + meta `_ZeroLinear` 零初始化与 `DataParallelRunner` 缺失特征拦截；`dpace`/`dpal` 负 `chain_positions` 隔离；chunked/Liger parity、热启动冻结与 `--format sglang` 导出拦截。
