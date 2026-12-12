"""Authoritative fallback descriptions for config fields without inline doc comments.

Keyed by ``ClassName -> {field_name: description}`` and resolved along ``cls.__mro__``
so shared base-class fields (such as ``RotarySpec``, ``AttentionSpec``, ``GQASpec``,
and ``BlockProtocol``) are documented once in a single place.

``tests/test_scripts/test_generate_config_schema.py`` verifies both:
1. 100% of fields in ``docs/data/config_schema.json`` have a non-empty description.
2. Every ``(ClassName, field_name)`` entry here maps to a real live config class and field.
"""

from __future__ import annotations

FIELD_DESCRIPTIONS: dict[str, dict[str, str]] = {
    # --- Run Config top-level & initialization sub-models ---
    "Config": {
        "model": "Target model path, frozen weight keys, dtype, and SGLang server flags.",
        "data": "Training data source, chat template, token length, and preprocessing options.",
        "training": "Objective, loss terms, optimizer, learning-rate schedule, and parallelism.",
        "tracking": "Experiment logger selection and credentials (W&B, SwanLab, MLflow, TensorBoard).",
        "profiling": "Bounded PyTorch profiler step window and shape recording controls.",
        "runtime": "Streaming feature-queue watermarks, producer leases, and memory caps.",
        "deployment": "Colocated or disaggregated process topology, Mooncake store, and capture servers.",
    },
    "InitializationConfig": {
        "checkpoint": "Canonical checkpoint directory loaded for weights-only initialization (excludes weights_from and from_target).",
        "weights_from": "Selective weight import from a checkpoint with optional key remapping and allowed new modules.",
        "from_target": "Mapping of draft parameter prefixes copied from the target model at initialization.",
        "adapter": "Optional checkpoint format adapter name (requires initialization.checkpoint).",
    },
    "WeightsFromConfig": {
        "checkpoint": "Source checkpoint directory to import weights from.",
        "mapping": "Optional parameter-name remapping dictionary applied during weight import.",
        "allow_new": "Draft module or parameter prefixes allowed to stay freshly initialized when absent from the source checkpoint.",
    },
    # --- Draft Config root ---
    "DraftConfig": {
        "hidden_size": "Draft decoder hidden width.",
        "vocab_size": "Full target model vocabulary size.",
        "draft_vocab_size": "Output head vocabulary size (equals vocab_size for full-vocab drafts, smaller for pruned EAGLE3).",
        "max_position_embeddings": "Maximum sequence position supported by the draft rotary tables.",
        "initializer_range": "Standard deviation used to initialize newly created draft weights.",
        "tie_word_embeddings": "Share weights between input token embeddings and the output language-model head.",
        "attention_configs": "Named attention component definitions referenced by layer_configs.",
        "mlp_configs": "Named FFN or MoE component definitions referenced by layer_configs.",
        "conv_configs": "Named optional sublayer convolution definitions referenced by layer_configs.",
        "layer_configs": "Named decoder layer blueprints composing attention, mlp, and optional sublayer_conv.",
        "layer_types": "Ordered list of layer_configs names, one entry per draft decoder layer.",
        "norm_config": "Model-wide normalization component used for layer norms and final norm.",
        "residual_config": "Residual stream layout across decoder sublayers (standard, mhc, or gated_hc).",
        "rope_parameters": "Default rotary position embedding configuration for attention layers.",
        "spec_config": "Architecture-specific protocol, target feature taps, and prediction head settings.",
        "target_bindings": "Target weight tensors bound directly into the draft (such as embed_tokens and lm_head).",
        "target_logit_transform": "Logit scaling transform reproduced from the served target model before loss evaluation.",
    },
    "LayerSpec": {
        "attention": "Name of the attention entry in attention_configs used by this layer.",
        "mlp": "Name of the FFN or MoE entry in mlp_configs used by this layer.",
        "sublayer_conv": "Optional name of the sublayer convolution entry in conv_configs (used by DFlash2).",
        "mlp_output_clip": "Optional symmetric magnitude cap applied to the MLP sublayer output.",
    },
    # --- Attention components ---
    "AttentionSpec": {
        "rope_parameters": "Optional per-attention rotary override (null inherits top-level rope_parameters).",
    },
    "GQASpec": {
        "num_attention_heads": "Total number of query attention heads (must be divisible by num_key_value_heads).",
        "num_key_value_heads": "Number of key and value heads (equals num_attention_heads for MHA).",
        "head_dim": "Per-head projection width.",
        "qk_norm": "Apply normalization to query and key projections.",
        "attention_bias": "Include learnable linear biases on Q, K, V, and output projections.",
        "output_gate": "Multiply attention output by a learned sigmoid gate before the output projection.",
        "is_causal": "Apply a causal mask so tokens only attend to current and earlier positions.",
        "sliding_window": "Optional per-token sliding-window width (null attends to the full visible prefix).",
        "attention_dropout": "Attention dropout probability in [0, 1) applied during training.",
        "qk_norm_position": "Apply Q/K normalization before_rope or after_rope (requires qk_norm=true).",
        "qk_norm_scope": "Normalize each head independently (head) or across the full projection (projection).",
        "qk_norm_config": "Optional custom norm node for Q/K normalization (null reuses model norm_config).",
    },
    "MLASpec": {
        "num_attention_heads": "Total number of query attention heads.",
        "q_lora_rank": "Low-rank query compression width (null uses a direct full-rank query projection).",
        "kv_lora_rank": "Latent key-value compression width.",
        "qk_nope_head_dim": "Non-rotary query/key head width.",
        "qk_rope_head_dim": "Even rotary query/key head width.",
        "v_head_dim": "Value head width before the output projection.",
        "attention_bias": "Include learnable linear biases on MLA projections.",
        "is_causal": "Apply a causal mask across positions.",
        "sliding_window": "Optional per-token sliding-window width (null disables windowing).",
        "attention_dropout": "Attention dropout probability in [0, 1) applied during training.",
    },
    "DeepseekV4AttentionSpec": {
        "num_attention_heads": "Total number of query heads sharing the single KV head (divisible by o_groups).",
        "head_dim": "Per-head width shared by queries and the single key/value head.",
        "qk_rope_head_dim": "Even width of the trailing rotary slice on each head (at most head_dim).",
        "q_lora_rank": "Low-rank query bottleneck width between q_a_proj and q_b_proj.",
        "o_groups": "Number of block-diagonal head groups in the grouped output projection o_a_proj.",
        "o_lora_rank": "Per-group low-rank width produced by o_a_proj before o_b_proj.",
        "is_causal": "Apply a causal mask across positions.",
        "sliding_window": "Optional per-token sliding-window width (null disables per-token windowing).",
        "attention_dropout": "Attention dropout probability in [0, 1) applied during training.",
    },
    # --- MLP / MoE / Conv / Norm / Residual / Logits / RoPE ---
    "DenseFFNSpec": {
        "intermediate_size": "Hidden width of the feed-forward intermediate projection.",
        "hidden_act": "Elementwise activation function (silu, swish, gelu, gelu_pytorch_tanh, or relu).",
    },
    "MoEFFNSpec": {
        "num_experts": "Total number of routed experts in the layer.",
        "num_experts_per_tok": "Number of routed experts activated per token (top-k).",
        "experts": "Per-expert FFN configuration shared across all routed experts.",
        "shared_expert": "Optional always-active shared expert FFN summed with the routed output.",
        "shared_expert_gate": "Gate the shared expert output with a learned sigmoid scalar per token.",
        "router": "Top-k router scoring, normalization, scaling, and expert-bias settings.",
    },
    "MoEExpertSpec": {
        "intermediate_size": "Per-expert intermediate FFN width.",
        "hidden_act": "Expert activation function (silu, swish, gelu, gelu_pytorch_tanh, relu, or relu2).",
        "gated": "Use gated MLP structure act(gate) * up when true, or plain act(up) when false.",
        "swiglu_limit": "Optional SwiGLU clamp limit capping gate at +limit and up to [-limit, +limit].",
    },
    "MoERouterSpec": {
        "scoring": "Router affinity function over expert logits (softmax, sigmoid, or sqrtsoftplus).",
        "normalize_top_k": "Renormalize selected top-k expert weights to sum to 1 before route_scale.",
        "route_scale": "Positive multiplier applied to the selected expert weights.",
        "expert_bias": "Maintain an FP32 per-expert bias buffer that shifts top-k selection without scaling weights.",
    },
    "GroupedCausalConvSpec": {
        "kernel_size": "Causal temporal kernel width across adjacent slots within a block.",
        "group_size": "Channel width per convolution group (must divide hidden_size).",
    },
    "RMSNormSpec": {
        "eps": "Positive variance epsilon added inside the RMS denominator.",
        "weight_offset": "Scale parameterization: 0 multiplies by w, 1 multiplies by (1 + w).",
        "has_weight": "Allocate a learnable scale vector when true, or normalize without weights when false.",
    },
    "MHCResidualSpec": {
        "num_streams": "Number of parallel hyper-connection residual streams carried across sublayers (>= 2).",
        "sinkhorn_iters": "Number of Sinkhorn normalization iterations applied to the stream-mixing matrix.",
    },
    "GatedHCResidualSpec": {
        "num_streams": "Number of parallel hyper-connection residual streams (>= 2).",
        "lowrank": "Low-rank bottleneck width of the gated stream mixer.",
        "rms_eps": "RMSNorm epsilon used when normalizing residual branches.",
        "per_branch_norm": "Normalize each residual stream independently before mixing.",
        "weight_offset": "RMSNorm weight offset: 0 uses w, 1 uses (1 + w).",
        "final_mixer": "Apply a learned final stream mixer before collapsing streams at backbone output.",
    },
    "MuPLogitTransformSpec": {
        "multiplier": "Scalar muP output multiplier applied to logits so draft training matches target serving.",
    },
    "RotarySpec": {
        "rope_theta": "Base period theta used to compute inverse rotary frequencies.",
        "partial_rotary_factor": "Fraction of each head's rotary input width that receives RoPE in (0, 1].",
        "interleaved": "Pair adjacent even/odd dimensions (true) instead of split-half dimensions (false).",
    },
    "LinearRoPESpec": {
        "factor": "Linear position downscaling factor (> 0).",
    },
    "DynamicNTKRoPESpec": {
        "factor": "NTK frequency scaling factor (> 0).",
        "original_max_position_embeddings": "Pre-extension context length of the base model.",
    },
    "Llama3RoPESpec": {
        "factor": "Long-wavelength scaling factor applied past the low-frequency boundary.",
        "low_freq_factor": "Lower wavelength boundary factor where smooth interpolation begins.",
        "high_freq_factor": "Upper wavelength boundary factor below which frequencies stay unscaled.",
        "original_max_position_embeddings": "Original pretraining context length used to compute wavelengths.",
    },
    "MultiAxisRoPESpec": {
        "mrope_section": "Three non-negative rotary pair counts partitioning the rotary dimension across axes.",
        "mrope_interleaved": "Interleave the three multi-axis rotary sections across frequency pairs.",
    },
    "YaRNSpec": {
        "factor": "Context extension scaling factor.",
        "original_max_position_embeddings": "Original pretraining context length before YaRN extension.",
        "attention_factor": "Amplitude multiplier applied to rotary cosine and sine tables.",
        "beta_fast": "Fast-rotation ramp boundary controlling high-frequency extrapolation.",
        "beta_slow": "Slow-rotation ramp boundary controlling low-frequency interpolation.",
        "truncate": "Truncate YaRN ramp boundary indices to integers.",
        "mscale_all_dim": "Non-negative MLA full-score attention scaling coefficient.",
    },
    # --- Architecture specs & nested heads/blocks ---
    "BlockProtocol": {
        "block_size": "Total number of token slots processed per parallel draft block.",
    },
    "DominoBlockSpec": {
        "shift_label": "Predict from slot 0 across all block_size slots when true, or start at slot 1 when false.",
    },
    "TargetFeatureSpec": {
        "hidden_size": "Target model hidden dimension (must match the target config).",
        "mask_token_id": "Token ID placed in unconditioned draft mask slots within each block.",
        "target_layer_ids": "Target transformer layer indices tapped for context feature conditioning.",
        "hidden_source": "Optional named tap location when capturing non-default target hidden states.",
    },
    "AuxiliaryFeatureSpec": {
        "target_layer_ids": "Target transformer layer indices concatenated and fused into the draft input.",
        "hidden_size": "Target model hidden width per captured auxiliary layer.",
    },
    "FinalHiddenFeatureSpec": {
        "hidden_size": "Target model final hidden state width fed into the MTP module.",
    },
    "MTPConditioningSpec": {
        "hidden_size": "Hidden width of the target model's native MTP representation.",
        "conditioning": "How native MTP hidden states fuse with T1's token embedding (replace or residual modes).",
        "residual_rank": "Low-rank bottleneck width for residual_lowrank* conditioning modes (null otherwise).",
        "residual_eps": "RMSNorm epsilon for residual_lowrank* conditioning modes (null otherwise).",
        "drop_anchor": "Start each block directly at T1+h_MTP (true) or keep the verified anchor at slot 0 (false).",
    },
    "DFlashSpec": {
        "block": "Anchored block size and label-shift protocol.",
        "target_features": "Captured target hidden-layer taps and mask token ID.",
        "mtp": "Optional external first-candidate conditioning from the target's native MTP head.",
    },
    "DFlash2Spec": {
        "block": "Anchored block size and label-shift protocol.",
        "target_features": "Captured target hidden-layer taps and mask token ID.",
        "mtp": "Optional external first-candidate conditioning from the target's native MTP head.",
        "selector_rank": "Hidden bottleneck width of DFlash2's top-k candidate selector head.",
        "selector_top_k": "Number of top draft vocabulary candidates scored per slot by the selector head.",
        "output_multiplier": "Positive scalar multiplier applied to draft output logits.",
        "final_logit_softcapping": "Optional tanh softcap threshold applied to final logits (null disables softcapping).",
    },
    "DSparkSpec": {
        "block": "Draft-only block protocol defining the number of slots per block.",
        "target_features": "Captured target hidden-layer taps and mask token ID.",
        "mtp": "Optional external first-candidate conditioning from the target's native MTP head.",
        "markov": "Optional low-rank Markov head injecting predecessor token embeddings across slots.",
        "confidence": "Optional acceptance-rate confidence head for dynamic draft verification length.",
    },
    "MarkovHeadSpec": {
        "type": "Recurrent coupling variant across block slots (vanilla, gated, or rnn).",
        "rank": "Low-rank bottleneck width of the Markov head projection.",
    },
    "ConfidenceHeadSpec": {
        "with_markov": "Concatenate the Markov predecessor embedding into the confidence head input.",
        "bias": "Include a learnable scalar bias on the confidence linear projection.",
    },
    "DominoSpec": {
        "block": "Block size (>= 2) and label-shift alignment protocol.",
        "target_features": "Captured target hidden-layer taps and mask token ID.",
        "mtp": "Optional external first-candidate conditioning from the target's native MTP head.",
        "gru": "Sequential GRU correction head applied over the block suffix.",
        "pure_draft_prefix_len": "Number of leading predicted slots kept on raw backbone logits before the GRU suffix.",
    },
    "GRUHeadSpec": {
        "hidden_size": "Recurrent hidden state width of the Domino GRU cell.",
        "projection_size": "Projected predecessor token-embedding width fed into the GRU cell.",
    },
    "DSpineSpec": {
        "block": "Anchored block size and label-shift protocol.",
        "target_features": "Captured target hidden-layer taps and mask token ID.",
        "injection": "Adjacent causal inter-layer message-passing widths.",
    },
    "AdjacentInjectionSpec": {
        "transfer_rank": "Low-rank transfer bottleneck width passed between adjacent positions across depth.",
        "message_size": "Intermediate projected message width of the adjacent causal injection module.",
    },
    "Eagle3Spec": {
        "target_features": "Target auxiliary hidden layers concatenated and fused at the draft input.",
        "normalize_features": "Apply RMSNorm to fused target features before entering the decoder layer.",
        "norm_output": "Apply final_norm to the recurrent output fed both to lm_head and the next rollout step.",
        "attention_fusion": "Project concatenated [Norm(embed), Norm(hidden)] from 2H to H via eh_proj (EAGLE4).",
        "post_mlp_norm": "Normalize the recurrent state with a separate post_mlp_layernorm (requires norm_output=false).",
        "retrieval_head": "Optional two-stage SVD low-rank retrieval head specification for EAGLE4 serving export.",
    },
    "RetrievalHeadSpec": {
        "rank": "Truncated SVD rank of the low-rank candidate retrieval projection.",
        "num_candidates": "Number of top candidate token IDs retrieved and rescored by the dense lm_head.",
    },
    "PEagleSpec": {
        "target_features": "Target auxiliary hidden layers fused into the parallel EAGLE decoder stack.",
        "norm_before_residual": "Normalize hidden states before adding the residual connection.",
        "pad_token_id": "Optional padding token ID excluded from parallel rollout positions.",
        "mask_token_id": "Token ID used at masked parallel rollout slots.",
    },
    "MTPSpec": {
        "target_features": "Target final hidden state specification consumed by the native MTP draft layer.",
    },
}


def lookup_field_description(cls: type, field_name: str) -> str:
    """Resolve fallback description for ``field_name`` walking ``cls.__mro__``."""
    for base in cls.__mro__:
        if base is object:
            continue
        table = FIELD_DESCRIPTIONS.get(base.__name__)
        if table and field_name in table:
            return table[field_name]
    return ""
