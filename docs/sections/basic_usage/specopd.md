# Experimental full-attention SpecOPD

This Python training program uses a standard unshifted DFlash draft with
the same vocabulary as its frozen Qwen3 teacher. Bind and freeze the
configured target weights before constructing the program. Use unpacked
reference sequences with right padding. Supply token IDs, a response loss
mask, optionally an attention mask (all shaped batch by sequence), and
aligned DFlash auxiliary hidden states (batch by sequence by feature width).
Provide one distinct string ID per row.

## Local correctness check

With a prepared draft, a full-attention Qwen3 causal LM (eager or SDPA),
and a two-row batch on the same device:

```python
from specforge.algorithms.specopd.objective import DFlashSpecOPD
from specforge.algorithms.specopd.target import Qwen3TreeTarget

program = DFlashSpecOPD(
    draft, Qwen3TreeTarget(target), num_anchors=8,
    temperature=1.0, eos_token_id=target.config.eos_token_id,
)
result = program(batch, sample_ids=["a", "b"], step=0)
result.loss.backward()
```

Each sampled proposal sees its reference prefix and its own predecessors.
The target scores each token from its parent row. EOS contributes once.
The loss at slot i is one minus the cumulative product of distribution
overlaps through i. Each overlap sums the minimum of the two probabilities
over the vocabulary. Sum the loss
and valid counts across chunks of 32 branches before dividing within a
microbatch. The runner averages microbatches, including zero contributions
from empty ones.

The local mask is quadratic. The default limit of 4,096 packed tokens must
fit the trunk plus at least one branch. See
`tests/test_runtime/test_specopd_program.py` for an optimizer update with
`DataParallelRunner`. This program has no registered CLI recipe.

## Remote scoring

Use a dedicated DFlash capture plugin server with
`SPECFORGE_SPEC_CAPTURE=1` and `SPECFORGE_SPECOPD_EXPERIMENTAL_TREE=1`.
Use deterministic, non-overlapping FlashInfer execution with PP=1, matching
attention and model TP, no prefix cache, no chunked prefill and no prefill
CUDA graphs. Allow 18,432 packed tokens including the reference trunk.
Use the same full-attention model and capture layers as the reference data.

Construct an `OfflineCaptureClient` with the DFlash capture layout and
`tree_head_weight=head.weight` from the frozen target output head. Pass
`RemoteSGLangTreeTarget(client, head, target_id=target_model_path)` from
`specforge.algorithms.specopd.remote` in place of `Qwen3TreeTarget`.
Keep the client alive until all scoring calls finish and close it afterward.
The client checks the server head manifest and each proposal digest.

Before scaling, compare remote rows with causal replay on the same inputs,
test long prompts, exercise failure handling across ranks and verify a
checkpoint round trip. CPU tests do not exercise the live SGLang hooks.
