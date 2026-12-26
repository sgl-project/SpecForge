"""Host-side sizing policies for sequence padding and block anchor sampling."""


def padded_sequence_length(length: int) -> int:
    """Use the longest sequence in the batch by default."""
    return length


def eligible_anchors(
    valid, *, min_anchor: int = 0, anchor_span: int = 2, document_ids=None
):
    """Boolean [batch, sequence - 1] mask of sequence indices eligible as block anchors.

    An index ``a`` is eligible iff ``a >= min_anchor`` and all ``anchor_span``
    consecutive tokens ``a .. a + anchor_span - 1`` are valid (in-bounds and
    supervised). The block protocol supplies both: ``anchor_span=2`` (A, T1)
    without MTP conditioning, ``min_anchor=1, anchor_span=3`` (A, T1, T2) with it.
    With ``document_ids``, apply these conditions within each document. A
    one-token pack returns one false entry so it can form an inactive block.
    """
    if anchor_span < 2:
        raise ValueError(f"anchor_span must be at least 2, got {anchor_span!r}")
    if min_anchor < 0:
        raise ValueError(f"min_anchor must be non-negative, got {min_anchor!r}")
    if document_ids is not None and valid.shape[1] == 1:
        # A singleton pack still needs a masked block to participate in backward.
        return valid.new_zeros(valid.shape)
    eligible = valid[:, :-1] & valid[:, 1:]
    if anchor_span > 2:
        valid_tail = valid.shape[1] - anchor_span + 1
        if valid_tail <= 0:
            return eligible.new_zeros(eligible.shape)
        eligible = eligible.clone()
        eligible[:, valid_tail:] = False
        for offset in range(2, anchor_span):
            eligible[:, :valid_tail] &= valid[:, offset : offset + valid_tail]
    if min_anchor > 0:
        if anchor_span == 2:
            eligible = eligible.clone()
        eligible[:, :min_anchor] = False
    if document_ids is not None:
        # Both the left context required by MTP and the full supervised span
        # must belong to the anchor's document.
        width = valid.shape[1] - anchor_span + 1 - min_anchor
        if width > 0:
            eligible[:, min_anchor : min_anchor + width] &= (
                document_ids[:, :width] == document_ids[:, -width:]
            )
    return eligible


def anchor_capacity(
    valid, *, min_anchor: int = 0, anchor_span: int = 2, document_ids=None
) -> int:
    """Use the largest number of eligible anchor positions in a row."""
    eligible = eligible_anchors(
        valid, min_anchor=min_anchor, anchor_span=anchor_span, document_ids=document_ids
    )
    return int(eligible.sum(-1).max()) if eligible.shape[1] else 0
