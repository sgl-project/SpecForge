# coding=utf-8
"""Shared tiny synthetic fixtures for canonical runtime GPU tests.

Not a test module (no ``test_`` prefix). Builds a tiny EAGLE3 draft model, a
frozen target LM head, a vocab mapping, and offline ``.ckpt`` feature files — all from
random tensors, with NO model download. Offline batches are materialized through
the same manifest-reader and feature-loader path used by training.
"""

import json
import os

import torch

H = 64
V = 256
D = 64


def tiny_config(
    kind="eagle3",
    *,
    hidden=H,
    vocab=V,
    draft_layers=1,
    block_size=4,
    mask_token_id=0,
    markov_rank=8,
):
    from dataclasses import replace

    from tests.test_config.draft_fixtures import draft_config
    from tests.test_config.test_draft_eagle3_spec import eagle_config
    from tests.test_modeling.test_canonical_domino import model_config as domino_config
    from tests.test_modeling.test_canonical_dspark import model_config as dspark_config

    config = {
        "eagle3": eagle_config,
        "dflash": draft_config,
        "domino": domino_config,
        "dspark": dspark_config,
    }[kind]()
    spec = config.spec_config
    features = replace(
        spec.target_features,
        target_layer_ids=(0, 1, 2) if kind == "eagle3" else (1,),
        hidden_size=hidden,
    )
    if kind != "eagle3":
        features = replace(features, mask_token_id=mask_token_id)
        spec = replace(spec, block=replace(spec.block, block_size=block_size))
    if kind == "domino":
        spec = replace(
            spec, gru=replace(spec.gru, hidden_size=hidden // 2, projection_size=hidden)
        )
    if kind == "dspark":
        spec = replace(
            spec, markov=replace(spec.markov, type="vanilla", rank=markov_rank)
        )
    return replace(
        config,
        hidden_size=hidden,
        vocab_size=vocab,
        draft_vocab_size=D if kind == "eagle3" else vocab,
        max_position_embeddings=512,
        target_bindings=(),
        target_logit_transform=None,
        layer_types=(config.layer_types[0],) * draft_layers,
        attention_configs={
            name: replace(node, head_dim=hidden // 4)
            for name, node in config.attention_configs.items()
        },
        mlp_configs={
            name: replace(node, intermediate_size=hidden * 2)
            for name, node in config.mlp_configs.items()
        },
        spec_config=replace(spec, target_features=features),
    )


def build_runner(model, backend):
    """A step runner over an objective model, as ``backend`` wrapped it or bare."""
    from torch.nn.parallel import DistributedDataParallel

    from specforge.training.program import program_spec
    from specforge.training.runner import DataParallelRunner

    runtime = model.module if isinstance(model, DistributedDataParallel) else model
    return DataParallelRunner(model, backend, program_spec(runtime))


def forward_program(model, batch, ctx=None, **replay):
    """One forward of an objective model on ``batch``, placed as a runner places it.

    Required inputs are checked, host inputs derived and tensors moved to the
    model's device; the model's mode and gradients are the caller's.
    """
    from specforge.training.contracts import StepContext

    runner = build_runner(model, backend=None)
    return runner._forward(batch, ctx or StepContext(), **replay)


class FakeProgram(torch.nn.Module):
    """Base of test programs: a subclass's forward returns an ``ObjectiveResult``."""

    frozen_modules = ()
    delayed_scales = None

    def host_inputs(self, tensors, *, sample_ids, epoch):
        return {}

    def replay_arguments(self, replay_values, *, prepass=False):
        """The pooled sums as they came, under ``replay_values``."""
        return {"replay_values": dict(replay_values)} if replay_values else {}

    def kernel_record(self):
        return {}

    def draft_state(self, state):
        return dict(state)


def fake_spec(*inputs, name="test", **declarations):
    """The declarations of a test program that requires ``inputs``."""
    from specforge.training.contracts import ProgramSpec

    return ProgramSpec(name=name, inputs=tuple(inputs), **declarations)


def reference_runtime(
    dtype=torch.float32,
    *,
    master_dtype=torch.float32,
    sharding_strategy="SHARD_GRAD_OP",
):
    """The reference runtime of a draft whose trainable parameters are ``dtype``.

    Its ``precision`` is what an ``FSDPTrainingBackend`` that wraps with FSDP
    is given. ``master_dtype=None`` declares a plain torch optimizer, which
    updates the parameters themselves.
    """
    from dataclasses import replace

    from specforge.training.contracts import TrainingRuntime

    runtime = TrainingRuntime.resolve(
        "fsdp", model_dtype=dtype, sharding_strategy=sharding_strategy
    )
    return replace(
        runtime, precision=replace(runtime.precision, master_dtype=master_dtype)
    )


def train_window(runner, batches, ctx=None):
    """Run ``batches`` as one optimizer window and return the update's metrics."""
    from dataclasses import replace

    from specforge.training.contracts import StepContext
    from specforge.training.frame import run_window

    ctx = replace(ctx or StepContext(), accumulation_steps=len(batches))
    return run_window(runner, iter(batches), ctx)


def _available_port(preferred: str) -> str:
    """Return ``preferred`` if free on loopback, otherwise an ephemeral free port."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", int(preferred)))
            return str(preferred)
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def build_single_rank_distributed(port="29561"):
    """Make this process a one-rank job once and return its topology.

    When the default group is already up (an earlier call or another test),
    this returns the one-process topology over that group.
    """
    import torch.distributed as dist

    from specforge.distributed import Topology, init_distributed

    if dist.is_available() and dist.is_initialized():
        # Only a one-rank default group matches the one-process topology.
        assert dist.get_world_size() == 1, "the default group has more than one rank"
        return Topology(device_type="cuda", world_group=dist.group.WORLD)
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = _available_port(port)
    torch.cuda.set_device(0)
    return init_distributed(timeout=10, tp_size=1)


def init_rank_distributed(
    rank,
    world_size,
    *,
    port,
    tp_size=1,
    sp_ulysses_size=1,
    sp_ring_size=1,
):
    """Initialize one rank with the canonical target/draft topology; return it.

    Defaults preserve the world-sized FSDP/DP layout used by the two-rank
    runtime tests. The explicit TP/SP arguments let the numerical parity gate
    exercise production trainer-TP1 x SP2 groups without a second initializer.
    """
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = port
    os.environ["SPECFORGE_DEVICE"] = "cuda"
    torch.cuda.set_device(rank)
    from specforge.distributed import init_distributed

    return init_distributed(
        timeout=60,
        tp_size=tp_size,
        sp_ulysses_size=sp_ulysses_size,
        sp_ring_size=sp_ring_size,
    )


def write_draft_config(path):
    with open(path, "w") as f:
        from specforge.config.draft.codec import encode_config

        json.dump(encode_config(tiny_config()), f)
    return path


def write_target_head_dir(d, hidden=H, vocab=V):
    from safetensors.torch import save_file

    os.makedirs(d, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "intermediate_size": 128,
    }
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    save_file(
        {"lm_head.weight": torch.randn(vocab, hidden, dtype=torch.float32)},
        os.path.join(d, "model.safetensors"),
    )
    return d


def write_vocab_mapping(path, vocab=V, draft_vocab=D, seed=0):
    g = torch.Generator().manual_seed(seed)
    draft_ids = torch.randperm(vocab, generator=g)[:draft_vocab].sort().values
    t2d = torch.zeros(vocab, dtype=torch.bool)
    t2d[draft_ids] = True
    d2t = (draft_ids - torch.arange(draft_vocab)).to(torch.int64)
    torch.save({"t2d": t2d, "d2t": d2t}, path)
    return path


def write_offline_files(d, n=4, seq=16, hidden=H, vocab=V, seed=0):
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    for i in range(n):
        torch.save(
            {
                "input_ids": torch.randint(0, vocab, (seq,), generator=g),
                "loss_mask": torch.ones(seq, dtype=torch.long),
                # prepared offline features are bf16 (target ran in bf16)
                "hidden_state": torch.randn(1, seq, hidden, generator=g).to(
                    torch.bfloat16
                ),
                "aux_hidden_state": torch.randn(1, seq, 3 * hidden, generator=g).to(
                    torch.bfloat16
                ),
            },
            os.path.join(d, f"{i:04d}.ckpt"),
        )
    return d


def build_offline_eagle3_loader(
    hidden_states_path: str,
    *,
    batch_size: int,
    run_id: str = "data",
    ttt_length: int = 3,
    max_len: int = 512,
    ref_slice: slice | None = None,
):
    """Build the canonical fixed-ref EAGLE3 loader used by runtime tests."""
    from specforge.runtime.data_plane import FeatureDataLoader, LocalFeatureStore
    from tests.test_algorithms.fixtures import builtin_algorithm_registry

    algorithm = builtin_algorithm_registry().resolve("eagle3")
    provider = algorithm.providers.offline_for("text")
    reader = provider.build_reader(
        hidden_states_path,
        run_id=run_id,
        ttt_length=ttt_length,
        max_len=max_len,
    )
    refs = reader.read()
    if ref_slice is not None:
        refs = refs[ref_slice]
    return FeatureDataLoader(
        LocalFeatureStore(f"{run_id}-features"),
        refs=refs,
        batch_size=batch_size,
        collate_fn=provider.build_collator(),
        per_sample_transform=provider.build_normalizer(max_len),
        strategy=algorithm.name,
    )


def load_target_head(
    target_dir,
    *,
    lm_head_key=None,
    device=None,
    dtype=torch.bfloat16,
):
    from specforge.checkpoint.target import TargetWeights
    from specforge.utils import get_local_device

    keys = {"lm_head": lm_head_key} if lm_head_key is not None else None
    weight = TargetWeights(target_dir, keys=keys).resolve("lm_head").read()
    head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=dtype)
    with torch.no_grad():
        head.weight.copy_(weight.to(dtype=dtype))
    head.requires_grad_(False)
    return head.eval().to(
        device=get_local_device() if device is None else device, dtype=dtype
    )


def load_eagle3(
    config_path,
    target_dir,
    vocab_path,
    *,
    ttt=3,
    backend="sdpa",
    topology=None,
    **options,
):
    """The tiny EAGLE3 program; USP takes its groups from ``topology``."""
    from specforge.algorithms.objectives import build_objective_model
    from specforge.config.draft.codec import decode_config
    from specforge.modeling import build_draft_model

    with open(config_path) as stream:
        config = decode_config(json.load(stream))
    draft = build_draft_model(
        config, backend="sdpa" if backend in ("fa", "usp") else backend
    ).to(device="cuda", dtype=torch.bfloat16)
    draft.vocabulary.load_mapping(**torch.load(vocab_path, weights_only=True))
    draft.embed_tokens.requires_grad_(False)
    head = load_target_head(target_dir, lm_head_key="lm_head.weight")
    sequence_parallel = None
    if backend == "usp":
        from specforge.training.sequence_parallel import sequence_parallel_groups

        sequence_parallel = sequence_parallel_groups(topology)
    model = build_objective_model(
        draft,
        target_head=head,
        options=dict(ttt_length=ttt, **options),
        attention_backend=backend,
        sequence_parallel=sequence_parallel,
    )
    return model.cuda()


def build_eagle3(workdir, ttt=3):
    cfg = write_draft_config(os.path.join(workdir, "draft.json"))
    target = write_target_head_dir(os.path.join(workdir, "target"))
    vocab = write_vocab_mapping(os.path.join(workdir, "vocab_mapping.pt"))
    model = load_eagle3(cfg, target, vocab, ttt=ttt)
    return model, model.target_head


# --- DFlash fixtures ---------------------------------------------------------
# DFlash has its own feature schema: ``hidden_states`` is the concatenated
# target-layer capture (no EAGLE3 aux/target swap or target distribution).


def write_offline_files_dflash(d, n=4, seq=32, hidden=H, vocab=V, seed=0):
    """Write synthetic DFlash/Domino offline feature files."""
    os.makedirs(d, exist_ok=True)
    generator = torch.Generator().manual_seed(seed)
    for index in range(n):
        torch.save(
            {
                "input_ids": torch.randint(0, vocab, (seq,), generator=generator),
                "loss_mask": torch.ones(seq, dtype=torch.long),
                "hidden_states": torch.randn(1, seq, hidden, generator=generator).to(
                    torch.bfloat16
                ),
            },
            os.path.join(d, f"{index:04d}.ckpt"),
        )
    return d


def write_offline_files_dspark(
    d,
    n=4,
    seq=32,
    captured_width=H,
    target_hidden=H,
    vocab=V,
    seed=0,
):
    """Write synthetic DSpark offline target-layer and final-state features."""

    os.makedirs(d, exist_ok=True)
    generator = torch.Generator().manual_seed(seed)
    for index in range(n):
        torch.save(
            {
                "input_ids": torch.randint(0, vocab, (seq,), generator=generator),
                "loss_mask": torch.ones(seq, dtype=torch.long),
                "hidden_states": torch.randn(
                    1,
                    seq,
                    captured_width,
                    generator=generator,
                ).to(torch.bfloat16),
                "target_last_hidden_states": torch.randn(
                    1,
                    seq,
                    target_hidden,
                    generator=generator,
                ).to(torch.bfloat16),
            },
            os.path.join(d, f"{index:04d}.ckpt"),
        )
    return d


def build_block_model(
    workdir,
    kind,
    *,
    hidden=H,
    vocab=V,
    target_layers=4,
    draft_layers=1,
    block_size=4,
    num_anchors=8,
    mask_token_id=0,
    attention_backend="sdpa",
    markov_rank=8,
):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from specforge.algorithms.objectives import build_objective_model
    from specforge.checkpoint.target import TargetWeights
    from specforge.modeling import build_draft_model

    target_config = Qwen3Config(
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=target_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        vocab_size=vocab,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    torch.manual_seed(1234)
    target_dir = os.path.join(workdir, kind + "_target")
    Qwen3ForCausalLM(target_config).save_pretrained(target_dir)
    config = tiny_config(
        kind,
        hidden=hidden,
        vocab=vocab,
        draft_layers=draft_layers,
        block_size=block_size,
        mask_token_id=mask_token_id,
        markov_rank=markov_rank,
    )
    draft = build_draft_model(config, backend=attention_backend).to(
        device="cuda", dtype=torch.bfloat16
    )
    target = TargetWeights(target_dir, keys={"lm_head": "lm_head.weight"})
    embed_weight = (
        target.resolve("embed_tokens").read().to(device="cuda", dtype=torch.bfloat16)
    )
    head_weight = (
        target.resolve("lm_head").read().to(device="cuda", dtype=torch.bfloat16)
    )
    target_head = torch.nn.Linear(
        head_weight.shape[1],
        head_weight.shape[0],
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        draft.embed_tokens.weight.copy_(embed_weight)
        draft.lm_head.weight.copy_(head_weight)
        target_head.weight.copy_(head_weight)
    draft.embed_tokens.requires_grad_(False)
    draft.lm_head.requires_grad_(False)
    target_head.requires_grad_(False).eval()
    if hasattr(draft, "initialize_transfer_space"):
        draft.initialize_transfer_space()
    options = dict(num_anchors=num_anchors)
    model = build_objective_model(
        draft, target_head=target_head, options=options
    ).cuda()
    layers = list(config.spec_config.target_features.target_layer_ids)
    return model, len(layers) * hidden, target_dir, layers


def build_dflash(workdir, **options):
    return build_block_model(workdir, "dflash", **options)


def build_domino(workdir, **options):
    return build_block_model(workdir, "domino", **options)


def build_dspark(workdir, **options):
    return build_block_model(workdir, "dspark", **options)[:2]


def on_host_fsdp1():
    """Patch FSDP1 to initialize on CPU (avoids macOS MPS probe in Gloo tests)."""
    from unittest import mock

    from torch.distributed.fsdp import FullyShardedDataParallel

    original = FullyShardedDataParallel.__init__

    def _init_on_cpu(self, module, *args, **kwargs):
        kwargs.setdefault("device_id", torch.device("cpu"))
        original(self, module, *args, **kwargs)

    return mock.patch.object(FullyShardedDataParallel, "__init__", _init_on_cpu)


_SINGLE_RANK_GLOO_SUBGROUPS: dict = {}


def gloo_single_rank():
    """Context manager yielding a single-rank Gloo process group.

    When the default process group is already up (e.g. a single-rank NCCL group
    reused across CUDA tests in the same ``unittest discover`` process), reuses
    one Gloo subgroup tied to ``WORLD`` so PyTorch's ``DeviceMesh`` / ``DTensor``
    dispatch cache never retains a destroyed subgroup handle.
    """
    import contextlib
    import tempfile

    import torch.distributed as dist

    @contextlib.contextmanager
    def _ctx():
        if dist.is_initialized():
            assert (
                dist.get_world_size() == 1
            ), "gloo_single_rank requires a single-rank default process group"
            if dist.get_backend() == "gloo":
                yield dist.group.WORLD
                return
            world_key = id(dist.group.WORLD)
            group = _SINGLE_RANK_GLOO_SUBGROUPS.get(world_key)
            if group is None:
                group = dist.new_group(backend="gloo")
                _SINGLE_RANK_GLOO_SUBGROUPS[world_key] = group
            yield group
            return
        with tempfile.TemporaryDirectory(prefix="gloo_r1_") as directory:
            dist.init_process_group(
                "gloo",
                init_method=f"file://{os.path.join(directory, 'store')}",
                rank=0,
                world_size=1,
            )
            try:
                yield dist.group.WORLD
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()

    return _ctx()


def _gloo_worker_entry(rank, world, store_path, out_dir, report_prefix, worker, args):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=world
    )
    try:
        result = worker(rank, world, out_dir, *args)
        if result is not None:
            torch.save(result, os.path.join(out_dir, f"{report_prefix}_{rank}.pt"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def spawn_gloo(worker, *args, world=2, workdir=None, prefix="gloo_"):
    """Run ``worker(rank, world, out_dir, *args)`` across ``world`` Gloo ranks.

    Returns a list of per-rank return values (in rank order) when ``worker``
    returns non-None values. Creates and cleans up a temporary directory unless
    ``workdir`` is supplied.
    """
    import tempfile
    import uuid

    import torch.multiprocessing as mp

    def _run(directory):
        tag = f"{worker.__name__}_{uuid.uuid4().hex[:8]}"
        store = os.path.join(directory, f"store_{tag}")
        report_prefix = f"_report_{tag}"
        mp.spawn(
            _gloo_worker_entry,
            args=(world, store, directory, report_prefix, worker, args),
            nprocs=world,
            join=True,
        )
        reports = []
        for rank in range(world):
            path = os.path.join(directory, f"{report_prefix}_{rank}.pt")
            if os.path.exists(path):
                reports.append(torch.load(path, weights_only=False))
        return reports

    if workdir is not None:
        return _run(workdir)
    with tempfile.TemporaryDirectory(prefix=prefix) as directory:
        return _run(directory)
