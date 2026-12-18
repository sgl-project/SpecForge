"""Unshifted capture records shared by canonical objective input preparation."""

from functools import partial


def _require_right_padding(mask):
    if (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError(
            "cached EAGLE attention requires contiguous context with right-padding"
        )


def normalize_sample(
    raw, *, keys, max_len, loss_mask_filter=None, require_right_padding=False
):
    import torch

    result = {}
    length = None
    optional = (
        ("attention_mask",)
        if "attention_mask" in raw and "attention_mask" not in keys
        else ()
    )
    for key in (*keys, *optional):
        if key in ("position_ids", "lengths"):
            continue  # These have independent position/document axes.
        value = raw[key]
        rank = 1 if key in ("input_ids", "loss_mask", "attention_mask") else 2
        if value.ndim == rank + 1 and value.shape[0] == 1:
            value = value.squeeze(0)
        if value.ndim != rank:
            raise ValueError(
                f"{key}: invalid capture tensor shape {tuple(value.shape)}"
            )
        value = value[:max_len]
        if length is not None and value.shape[0] != length:
            raise ValueError("capture tensors must have identical sequence lengths")
        length = value.shape[0]
        result[key] = value.unsqueeze(0)
    if loss_mask_filter is not None and not loss_mask_filter(result["loss_mask"][0]):
        raise ValueError(
            "offline record fails the objective's loss-mask requirement "
            f"({loss_mask_filter!r})"
        )
    if "lengths" in raw:
        lengths = raw["lengths"].flatten().long()
        if lengths.numel() == 0 or (lengths <= 0).any():
            raise ValueError("lengths must contain positive document lengths")
        starts = lengths.cumsum(0) - lengths
        result["lengths"] = lengths.minimum(length - starts)[starts < length]
    if "position_ids" in raw:
        positions = raw["position_ids"][..., :max_len]
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)
        elif positions.ndim == 2 and positions.shape[0] == 3:
            positions = positions.unsqueeze(1)
        if tuple(positions.shape) not in ((1, length), (3, 1, length)):
            raise ValueError("position_ids must align with the capture sequence")
        result["position_ids"] = positions
    if "attention_mask" in result:
        result["attention_mask"] = result["attention_mask"].bool()
        if require_right_padding:
            _require_right_padding(result["attention_mask"])
    else:
        result["attention_mask"] = torch.ones_like(
            result["input_ids"], dtype=torch.bool
        )
    return result


def shard_sequence(sample, *, rank, size, overlap):
    """Keep owned rows plus teacher lookahead, with global RoPE coordinates."""
    import torch

    if "lengths" in sample:
        raise ValueError("packed documents are not supported with USP")
    if "attention_mask" not in sample:
        sample = {
            **sample,
            "attention_mask": torch.ones_like(sample["input_ids"], dtype=torch.bool),
        }
    _require_right_padding(sample["attention_mask"].bool())
    length = sample["input_ids"].shape[1]
    chunk = (length + size - 1) // size
    start, width = rank * chunk, chunk + overlap
    result = {}
    for name, tensor in sample.items():
        axis = tensor.ndim - 1 if name == "position_ids" else 1
        part = tensor.movedim(axis, 0)[start : start + width]
        zeros = tensor.new_zeros(width - part.shape[0], *part.shape[1:])
        result[name] = torch.cat((part, zeros)).movedim(0, axis).contiguous()
    if "position_ids" not in result:
        result["position_ids"] = (
            torch.arange(start, start + width, device=sample["input_ids"].device)
            .unsqueeze(0)
            .expand(sample["input_ids"].shape[0], -1)
        )
    # DDP/FSDP averages the rank-local gradient. Each shard gets an equal
    # share of the unsharded denominator, independent of synthetic tail rows.
    result["shard_loss_denominator"] = torch.tensor(
        sample["input_ids"].numel() / size, device=sample["input_ids"].device
    )
    return result


def normalize_parallel_sample(raw, *, normalizer, rank, size, overlap):
    return shard_sequence(normalizer(raw), rank=rank, size=size, overlap=overlap)


def build_normalizer(
    max_len,
    *,
    keys,
    loss_mask_filter=None,
    overlap=1,
    require_right_padding=False,
    use_usp_preprocess=False,
    sp_rank=None,
    sp_size=None,
    **_options,
):
    """The record normalizer; under USP it keeps this rank's sequence shard.

    ``sp_rank`` and ``sp_size`` are the rank's place in the draft
    sequence-parallel group, from the job's topology; USP needs both.
    """
    normalizer = partial(
        normalize_sample,
        keys=keys,
        max_len=max_len,
        loss_mask_filter=loss_mask_filter,
        require_right_padding=require_right_padding,
    )
    if not use_usp_preprocess:
        return normalizer
    if sp_rank is None or sp_size is None:
        raise ValueError("USP preprocessing needs sp_rank and sp_size")
    return partial(
        normalize_parallel_sample,
        normalizer=normalizer,
        rank=sp_rank,
        size=sp_size,
        overlap=overlap,
    )


def pack(features, *, keys):
    """Pack a micro-batch's samples into one ``[1, total]`` row without padding.

    Each sample keeps its normalized (already truncated) tokens. The row
    records where samples and documents end so objectives can isolate them:

    * ``lengths``: document lengths in row order. A sample without its own
      ``lengths`` is one document; a pre-packed record keeps its documents.
    * ``sample_lengths``: tokens per sample, the unit of loss normalization.
    * ``position_ids``: positions restarting at zero for every sample, the
      positions the sample has when it is a micro-batch of its own.
    """
    import torch

    if not features:
        raise ValueError("cannot pack an empty feature batch")
    device = features[0]["input_ids"].device
    columns = {key: [] for key in keys}
    documents, samples = [], []
    for feature in features:
        if "position_ids" in feature or "shard_loss_denominator" in feature:
            raise ValueError(
                "varlen packing assigns positions itself; records with "
                "position_ids (sequence-parallel shards) cannot be packed"
            )
        ids = feature["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("varlen packing requires [1, length] sample records")
        length = ids.shape[1]
        if "attention_mask" in feature:
            # A right-padded record contributes only its real tokens.
            mask = feature["attention_mask"]
            if mask.shape != ids.shape:
                raise ValueError("attention_mask must align with input_ids [1, length]")
            real = mask.reshape(-1).bool()
            length = int(real.sum())
            if not real[:length].all():
                raise ValueError("varlen packing requires right-padded records")
        if length < 1:
            raise ValueError("varlen packing requires nonempty samples")
        for key in keys:
            value = feature[key]
            if value.shape[:2] != ids.shape:
                raise ValueError(f"{key} must align with input_ids [1, length]")
            columns[key].append(value[:, :length])
        if "lengths" in feature:
            own = feature["lengths"].reshape(-1).long()
            total_own = int(own.sum()) if own.numel() else 0
            if (own <= 0).any() or total_own not in (length, ids.shape[1]):
                raise ValueError("sample document lengths must partition the sample")
            if total_own != length:
                starts = own.cumsum(0) - own
                own = own.minimum(length - starts)[starts < length]
            documents.append(own.to(device=device))
        else:
            documents.append(torch.tensor([length], dtype=torch.long, device=device))
        samples.append(length)
    result = {key: torch.cat(columns[key], dim=1) for key in keys}
    total = sum(samples)
    result["attention_mask"] = torch.ones(1, total, dtype=torch.bool, device=device)
    result["position_ids"] = torch.cat(
        [torch.arange(n, device=device) for n in samples]
    )[None]
    result["lengths"] = torch.cat(documents)
    result["sample_lengths"] = torch.tensor(samples, dtype=torch.long, device=device)
    return result


def collate(features, *, keys, pad_to_length=None, varlen=False):
    import torch

    from specforge.algorithms.common.collation import pad_and_concatenate_features

    if varlen:
        return pack(features, keys=keys)
    # Streaming records already have a batch dimension; add their real length
    # mask before padding. Padding tokens must never become context keys.
    features = [
        {
            **feature,
            "attention_mask": feature.get(
                "attention_mask",
                torch.ones_like(feature["input_ids"], dtype=torch.bool),
            ),
        }
        for feature in features
    ]
    separate = {"position_ids", "lengths", "shard_loss_denominator"}
    all_keys = tuple(
        key for key in keys if key not in separate and key != "attention_mask"
    ) + ("attention_mask",)
    result = pad_and_concatenate_features(
        features,
        sequence_axes=dict.fromkeys(all_keys, 1),
        required_keys=all_keys,
        pad_to_length=pad_to_length,
    )
    if any("position_ids" in feature for feature in features):
        positions = []
        for feature in features:
            pos = feature.get("position_ids")
            if pos is None:
                ids = feature["input_ids"]
                pos = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
            width = result["input_ids"].shape[1] - pos.shape[-1]
            positions.append(torch.nn.functional.pad(pos, (0, width)))
        if any(pos.ndim == 3 for pos in positions):
            positions = [pos.expand(3, -1, -1) for pos in positions]
        result["position_ids"] = torch.cat(positions, dim=-2)
    if "shard_loss_denominator" in features[0]:
        result["shard_loss_denominator"] = torch.stack(
            [feature["shard_loss_denominator"] for feature in features]
        ).sum()
    if any("lengths" in feature for feature in features):
        if len(features) != 1:
            raise ValueError("packed documents require batch size one")
        result["lengths"] = features[0]["lengths"]
    return result


def build_collator(*, keys, varlen=False):
    from specforge.algorithms.common import batch_shapes

    return partial(
        collate,
        keys=keys,
        pad_to_length=batch_shapes.padded_sequence_length,
        varlen=varlen,
    )


def build_reader(hidden_states_path, *, strategy, keys, **kwargs):
    from specforge.runtime.data_plane.offline_reader import OfflineManifestReader

    return OfflineManifestReader(
        hidden_states_path,
        strategy=strategy,
        feature_keys=keys,
        feature_aliases={
            "hidden_states": ("aux_hidden_state",),
            "target_last_hidden_states": ("hidden_state",),
        },
        optional_features=(
            ("lengths", "attention_mask", "position_ids")
            if strategy == "eagle3"
            else ("lengths", "attention_mask")
        ),
        target_repr="hidden_state" if "target_last_hidden_states" in keys else None,
        **kwargs,
    )


def build_streaming_transform(
    config,
    topology,
    *,
    keys,
    loss_mask_filter=None,
    overlap=1,
):
    """Return a rank-local raw-stream transform, or None when USP is off.

    Streaming captures arrive once per logical sample. Under USP every peer in
    the draft sequence-parallel group must normalize that same sample and then
    keep its own sequence chunk (plus teacher lookahead) before collation.
    Non-USP runs keep the existing streaming path unchanged.
    """
    if config.training.attention_backend != "usp" or topology.sp_size <= 1:
        return None
    return build_normalizer(
        config.data.max_length,
        keys=keys,
        loss_mask_filter=loss_mask_filter,
        overlap=overlap,
        use_usp_preprocess=True,
        sp_rank=topology.sp_rank,
        sp_size=topology.sp_size,
    )
