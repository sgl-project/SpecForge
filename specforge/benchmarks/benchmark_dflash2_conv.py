"""Benchmark the fused DFlash2 grouped convolution against the eager path.

Reports, for eager and fused (``SPECFORGE_DFLASH2_FUSED_CONV=0`` / unset):

* numerics of one convolution side against an FP64 evaluation of the same
  BF16 inputs and parameters;
* forward+backward time and peak memory of one decoder layer's four
  convolution calls, with and without the kernel projections;
* forward+backward time and peak memory of the full DFlash2 draft.

Example::

    python -m specforge.benchmarks.benchmark_dflash2_conv \\
        --config specforge/config/draft/presets/qwen3.8-27b-dflash2.yaml --batch-size 2 \\
        --num-anchors 512 --context-length 4608
"""

import argparse
import contextlib
import copy
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.config.draft.codec import parse_draft
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.conv import GroupedCausalConv
from specforge.utils import get_device_type


def _device_and_module():
    device_type = get_device_type()
    if device_type == "npu":
        return torch.device("npu"), torch.npu
    return torch.device("cuda"), torch.cuda


@contextlib.contextmanager
def conv_mode(model, mode):
    """Temporarily select the same explicit convolution flag as training."""
    modules = [
        module for module in model.modules() if isinstance(module, GroupedCausalConv)
    ]
    previous = [module.use_fused for module in modules]
    try:
        for module in modules:
            module.use_fused = mode == "fused"
        yield
    finally:
        for module, enabled in zip(modules, previous):
            module.use_fused = enabled


def randomize_convs(model, generator_seed=0):
    """Give every convolution a non-trivial base and dynamic kernel."""
    generator = torch.Generator(device="cpu").manual_seed(generator_seed)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, GroupedCausalConv):
                base = torch.randn(module.base_kernel.shape, generator=generator)
                base = base * 0.1
                base[:, 0] += 1.0
                module.base_kernel.copy_(base)
                weight = torch.randn(
                    module.kernel_projection.weight.shape, generator=generator
                )
                module.kernel_projection.weight.copy_(weight * 0.02)


def time_fwd_bwd(step, warmup, iters):
    """Return mean milliseconds and peak extra allocated GiB for ``step``."""
    _, device_mod = _device_and_module()
    for _ in range(warmup):
        step()
    device_mod.synchronize()
    device_mod.reset_peak_memory_stats()
    baseline = device_mod.memory_allocated()
    start = device_mod.Event(enable_timing=True)
    end = device_mod.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        step()
    end.record()
    device_mod.synchronize()
    peak = (device_mod.max_memory_allocated() - baseline) / 1024**3
    return start.elapsed_time(end) / iters, peak


def errors(actual, expected):
    diff = (actual.double() - expected.double()).abs()
    scale = expected.double().abs().max().clamp_min(1e-30)
    return (
        diff.max().item(),
        (diff.max() / scale).item(),
        diff.square().mean().sqrt().item(),
    )


def convolve_step(conv, inputs, delta, grad_output):
    inputs = inputs.detach().clone().requires_grad_(True)
    delta = delta.detach().clone().requires_grad_(True)
    conv.zero_grad(set_to_none=True)
    output = conv._convolve(inputs, delta, side=0)
    output.backward(grad_output)
    return {
        "output": output.detach(),
        "grad_x": inputs.grad,
        "grad_delta": delta.grad,
        "grad_base": conv.base_kernel.grad[0],
    }


def report_numerics(conv, batch_size, num_tokens):
    device, _ = _device_and_module()
    hidden = conv.base_kernel.shape[-1]
    shape = (batch_size, num_tokens, hidden)
    inputs = torch.randn(shape, device=device).bfloat16()
    delta = (
        torch.randn(
            batch_size,
            num_tokens,
            conv.config.kernel_size,
            conv.num_groups,
            device=device,
        )
        * 0.1
    ).bfloat16()
    grad_output = torch.randn(shape, device=device).bfloat16()

    with conv_mode(conv, "fused"):
        fused = convolve_step(conv, inputs, delta, grad_output)
        fused_fp32 = convolve_step(
            copy.deepcopy(conv).float(),
            inputs.float(),
            delta.float(),
            grad_output.float(),
        )
    with conv_mode(conv, "eager"):
        eager = convolve_step(conv, inputs, delta, grad_output)
        eager_fp32 = convolve_step(
            copy.deepcopy(conv).float(),
            inputs.float(),
            delta.float(),
            grad_output.float(),
        )
        reference = convolve_step(
            copy.deepcopy(conv).double(),
            inputs.double(),
            delta.double(),
            grad_output.double(),
        )

    print("\n=== Numerics: one convolution side, BF16 inputs vs FP64 ===")
    print("(max_abs, max_abs / max|ref|, rms)")
    columns = (
        "eager bf16 vs fp64",
        "fused bf16 vs fp64",
        "eager fp32 vs fp64",
        "fused fp32 vs fp64",
        "fused vs eager bf16",
    )
    print(f"{'tensor':<11} " + " ".join(f"{column:<34}" for column in columns))
    for name in reference:
        row = [
            errors(eager[name], reference[name]),
            errors(fused[name], reference[name]),
            errors(eager_fp32[name], reference[name]),
            errors(fused_fp32[name], reference[name]),
            errors(fused[name], eager[name]),
        ]
        cells = " ".join(f"{a:.2e} {r:.2e} {s:.2e}".ljust(34) for a, r, s in row)
        print(f"{name:<11} {cells}")


def benchmark_layer_convs(layer, batch_size, num_tokens, warmup, iters):
    """Time a decoder layer's four convolution calls in isolation."""
    device, _ = _device_and_module()
    hidden = layer.attention_conv.base_kernel.shape[-1]
    shape = (batch_size, num_tokens, hidden)
    tensors = [
        torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
        for _ in range(4)
    ]
    grads = [torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(4)]
    convs = (layer.attention_conv, layer.mlp_conv)
    deltas = [
        (
            torch.randn(
                batch_size,
                num_tokens,
                conv.config.kernel_size,
                conv.num_groups,
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.1
        ).requires_grad_(True)
        for conv in convs
        for _ in range(2)
    ]

    def with_projection():
        outputs = []
        for index, conv in enumerate(convs):
            prepared, kernel = conv.prepare(tensors[2 * index])
            outputs += [prepared, conv.finish(tensors[2 * index + 1], kernel)]
        torch.autograd.backward(outputs, grads)

    def convolution_only():
        outputs = []
        for index, conv in enumerate(convs):
            for side in range(2):
                call = 2 * index + side
                outputs.append(conv._convolve(tensors[call], deltas[call], side=side))
        torch.autograd.backward(outputs, grads)

    print(
        f"\n=== One decoder layer, 4 conv calls: B={batch_size}, "
        f"tokens={num_tokens}, hidden={hidden} ==="
    )
    print(f"{'variant':<34} {'eager ms':>9} {'fused ms':>9} {'speedup':>8}", end="")
    print(f" {'eager GiB':>10} {'fused GiB':>10}")
    for label, step in (
        ("_convolve x4 (fwd+bwd)", convolution_only),
        ("prepare/finish x2 incl. projection", with_projection),
    ):
        results = {}
        for mode in ("eager", "fused"):
            with conv_mode(layer, mode):
                results[mode] = time_fwd_bwd(step, warmup, iters)
        (eager_ms, eager_gib), (fused_ms, fused_gib) = (
            results["eager"],
            results["fused"],
        )
        print(
            f"{label:<34} {eager_ms:>9.3f} {fused_ms:>9.3f} "
            f"{eager_ms / fused_ms:>7.2f}x {eager_gib:>10.3f} {fused_gib:>10.3f}"
        )


def benchmark_draft(model, config, args):
    """Time the full draft forward+backward on DFlash training-shaped inputs."""
    device, _ = _device_and_module()
    batch_size, seq_len = args.batch_size, args.context_length
    block_size = config.spec_config.block.block_size
    input_ids = torch.randint(config.vocab_size, (batch_size, seq_len), device=device)
    target_hidden = torch.randn(
        batch_size,
        seq_len,
        len(config.spec_config.target_features.target_layer_ids) * config.hidden_size,
        device=device,
        dtype=torch.bfloat16,
    )
    torch.manual_seed(0)
    blocks = prepare_blocks(
        config,
        {"input_ids": input_ids, "loss_mask": torch.ones_like(input_ids)},
        num_anchors=args.num_anchors,
    )
    anchors = blocks.anchors
    grad_output = torch.randn(
        *blocks.input_ids.shape, config.hidden_size, device=device, dtype=torch.bfloat16
    )

    def step():
        model.zero_grad(set_to_none=True)
        output = model(
            blocks.input_ids, target_hidden, blocks.layer_inputs, output_logits=False
        )
        output.hidden_states.backward(grad_output)

    print(
        f"\n=== Full DFlash2 draft ({config.num_hidden_layers} layers): "
        f"B={batch_size}, anchors={anchors.shape[1]}x{block_size}, "
        f"context={seq_len} ==="
    )
    results = {}
    for mode in ("eager", "fused"):
        with conv_mode(model, mode):
            results[mode] = time_fwd_bwd(step, args.warmup, args.iters)
            model.zero_grad(set_to_none=True)
    (eager_ms, eager_gib), (fused_ms, fused_gib) = results["eager"], results["fused"]
    print(f"{'':<34} {'eager':>9} {'fused':>9}")
    print(f"{'fwd+bwd ms':<34} {eager_ms:>9.2f} {fused_ms:>9.2f}")
    print(f"{'speedup':<34} {eager_ms / fused_ms:>8.3f}x")
    print(f"{'peak extra GiB':<34} {eager_gib:>9.3f} {fused_gib:>9.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", default="specforge/config/draft/presets/qwen3.8-27b-dflash2.yaml"
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=4608)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--skip-draft", action="store_true")
    parser.add_argument("--backend", default=None)
    args = parser.parse_args()

    device, device_mod = _device_and_module()
    backend = args.backend or ("sdpa" if device.type == "npu" else "flex_attention")
    print("PyTorch:", torch.__version__, "Device:", device_mod.get_device_name())
    config = parse_draft(
        yaml.safe_load(Path(args.config).read_text()), target_config=None
    )
    config = replace(config, target_bindings=(), target_logit_transform=None)
    torch.manual_seed(0)
    model = build_draft_model(
        config, backend=backend, device=device, dtype=torch.bfloat16
    )
    randomize_convs(model)
    num_tokens = args.num_anchors * config.spec_config.block.block_size

    report_numerics(
        model.backbone.layers[0].attention_conv, args.batch_size, num_tokens
    )
    benchmark_layer_convs(
        model.backbone.layers[0], args.batch_size, num_tokens, args.warmup, args.iters
    )
    if not args.skip_draft:
        benchmark_draft(model, config, args)


if __name__ == "__main__":
    main()
