"""Sample and document layout of a varlen (packed) micro-batch.

``training.batching=varlen`` packs a micro-batch's samples into one
``[1, total]`` row. The collator records ``sample_lengths`` (the unit of loss
normalization) and ``lengths`` (document lengths: the unit of attention isolation; a
plain sample is one document). Objectives that accept such rows derive the
per-position metadata here once per step.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PackedRow:
    """Where each sample and document of one packed row starts and ends.

    Attributes:
        sample_lengths: ``[samples]`` tokens per sample.
        document_lengths: ``[documents]`` tokens per document, in row order.
            Sample boundaries are always document boundaries.
        document_host: The same document lengths, read to the host once.
        sample_bounds: Host ``(start, end)`` row slice of every sample.
        sample_documents: Each sample's ``[documents]`` lengths.
        document_ids: ``[total]`` document index of every position.
        document_ends: ``[total]`` exclusive end of each position's document.
    """

    sample_lengths: Tensor
    document_lengths: Tensor
    document_host: tuple[int, ...]
    sample_bounds: tuple[tuple[int, int], ...]
    sample_documents: tuple[Tensor, ...]
    document_ids: Tensor
    document_ends: Tensor

    @property
    def num_samples(self):
        return len(self.sample_bounds)


def _validate_partition(name: str, lengths: list[int], total: int) -> None:
    if not lengths or min(lengths) < 1 or sum(lengths) != total:
        raise ValueError(
            f"{name} lengths must be positive and sum to the packed row "
            f"length {total}"
        )


def packed_row(batch):
    """Return the batch's packed layout, or None for a padded batch.

    Raises:
        ValueError: The metadata does not partition one packed row, or a
            sample boundary falls inside a document.
    """
    if "sample_lengths" not in batch:
        return None
    ids = batch["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("a varlen batch must be one packed [1, total] row")
    device, total = ids.device, ids.shape[1]
    raw_samples = batch["sample_lengths"].reshape(-1)
    if "lengths" in batch:
        raw_documents = batch["lengths"].reshape(-1)
        if raw_samples.device.type == "cpu" and raw_documents.device.type == "cpu":
            cpu_samples = raw_samples.to(dtype=torch.long)
            cpu_documents = raw_documents.to(dtype=torch.long)
            sample_host = cpu_samples.tolist()
            document_host = cpu_documents.tolist()
            _validate_partition("sample", sample_host, total)
            _validate_partition("document", document_host, total)
            if device.type == "cpu":
                samples, documents = cpu_samples, cpu_documents
            elif cpu_samples.is_pinned() and cpu_documents.is_pinned():
                samples = cpu_samples.to(device=device, non_blocking=True)
                documents = cpu_documents.to(device=device, non_blocking=True)
            else:
                both = torch.cat((cpu_samples, cpu_documents)).to(device=device)
                split = cpu_samples.numel()
                samples, documents = both[:split], both[split:]
        else:
            samples = raw_samples.to(device=device, dtype=torch.long)
            documents = raw_documents.to(device=device, dtype=torch.long)
            # one host read for both layouts
            host = torch.cat((samples, documents)).tolist()
            split = samples.numel()
            sample_host, document_host = host[:split], host[split:]
            _validate_partition("sample", sample_host, total)
            _validate_partition("document", document_host, total)
    else:
        if raw_samples.device.type == "cpu":
            cpu_samples = raw_samples.to(dtype=torch.long)
            sample_host = cpu_samples.tolist()
            _validate_partition("sample", sample_host, total)
            samples = (
                cpu_samples
                if device.type == "cpu"
                else cpu_samples.to(device=device, non_blocking=True)
            )
        else:
            samples = raw_samples.to(device=device, dtype=torch.long)
            sample_host = samples.tolist()
            _validate_partition("sample", sample_host, total)
        documents = samples
        document_host = sample_host
    bounds, documents_per_sample, cursor, first = [], [], 0, 0
    document_end = 0
    for length in sample_host:
        start, end = cursor, cursor + length
        last = first
        while document_end < end:
            document_end += document_host[last]
            last += 1
        if document_end != end:
            raise ValueError("sample boundaries must be document boundaries")
        bounds.append((start, end))
        documents_per_sample.append(documents[first:last])
        cursor, first = end, last
    count = documents.numel()
    document_ids = torch.repeat_interleave(
        torch.arange(count, device=device), documents, output_size=total
    )
    return PackedRow(
        sample_lengths=samples,
        document_lengths=documents,
        document_host=tuple(document_host),
        sample_bounds=tuple(bounds),
        sample_documents=tuple(documents_per_sample),
        document_ids=document_ids,
        document_ends=documents.cumsum(0)[document_ids],
    )


__all__ = ["PackedRow", "packed_row"]
