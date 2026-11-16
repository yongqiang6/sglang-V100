"""GPU-independent layout and topology rules for the four-rank ring collective."""

from typing import Sequence


def ring4_partners(rank: int, order: Sequence[int]) -> tuple[int, int]:
    """Return the two adjacent partners in a cyclic ordering of group ranks.

    For order (0, 1, 2, 3), exchange (0, 1)/(2, 3), then (0, 3)/(1, 2).
    Both rounds are matchings, and their union is exactly the supplied cycle.
    """
    if len(order) != 4 or set(order) != set(range(4)):
        raise ValueError("SGLANG_RING4_ORDER must be a permutation of 0,1,2,3")
    if rank not in range(4):
        raise ValueError("Ring4 requires a group rank in [0, 4)")
    position = order.index(rank)
    return order[position ^ 1], order[position ^ 3]


def ring4_workspace_size(max_bytes: int, num_blocks: int = 4) -> int:
    """Two epochs of FP16/FP32 inboxes, FP32 scratch, padded flags and counters."""
    if max_bytes <= 0 or max_bytes % 16 or max_bytes > 16 * 1024 * 1024:
        raise ValueError("Ring4 byte cap must be a multiple of 16 in (0, 16 MiB]")
    if not 1 <= num_blocks <= 16:
        raise ValueError("Ring4 needs between one and sixteen blocks")
    # Per epoch: max_bytes first-round input + 2*max_bytes second-round sum.
    # Scratch is local, reused only after the preceding kernel has completed.
    return 8 * max_bytes + (4 * 128 + 4) * num_blocks
