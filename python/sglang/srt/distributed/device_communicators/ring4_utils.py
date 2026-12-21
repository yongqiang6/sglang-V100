"""GPU-independent layout and topology rules for the four-rank ring collective."""

from statistics import median
from typing import NamedTuple, Sequence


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


def ring4_workspace_size(
    max_bytes: int, num_blocks: int = 4, tagged_packets: bool = False
) -> int:
    """Payload banks and metadata for separate flags or encoded u64 packets."""
    if max_bytes <= 0 or max_bytes % 16 or max_bytes > 16 * 1024 * 1024:
        raise ValueError("Ring4 byte cap must be a multiple of 16 in (0, 16 MiB]")
    if not 1 <= num_blocks <= 16:
        raise ValueError("Ring4 needs between one and sixteen blocks")
    # Untagged: two (C + 2C) banks and a 2C scratch. Tagged: two (2C + 4C)
    # encoded banks, no scratch, plus u64 counters for tag-wrap generations.
    payload_bytes = (12 if tagged_packets else 8) * max_bytes
    metadata_begin = (payload_bytes + 127) // 128 * 128
    counter_bytes = 8 if tagged_packets else 4
    return metadata_begin + (4 * 128 + counter_bytes) * num_blocks


class Ring4WorkspaceRegion(NamedTuple):
    """One fixed geometry's private payloads, flags and counters in an allocation."""

    max_bytes: int
    num_blocks: int
    offset: int
    size_bytes: int


# Exact FP16 message sizes. The first choice is the existing 4/16-CTA
# auto policy, retained on ties. Each tile covers 128 threads x 16 bytes.
RING4_CANDIDATES = {
    5120: ((4, 1), (2, 2)),
    20480: ((4, 4), (4, 3), (8, 2)),
    40960: ((16, 4), (8, 3), (12, 2), (16, 2)),
    61440: ((16, 4), (8, 4), (16, 2)),
    81920: ((16, 4), (12, 4), (16, 3)),
    122880: ((16, 4), (15, 4)),
}


def ring4_winner(rank_times):
    """Return the index and latency of each candidate (rank, candidate, round)."""
    scores = [
        median(max(step) for step in zip(*rounds))
        for rounds in zip(*rank_times)
    ]
    return min(range(len(scores)), key=scores.__getitem__), scores


def ring4_workspace_regions(
    max_bytes: int,
    num_blocks: int = 4,
    tagged_packets: bool = False,
    *,
    autotune: bool = False,
) -> tuple[Ring4WorkspaceRegion, ...]:
    """Plan fixed geometry, or 4/16-CTA regions for the opt-in zero/auto mode.

    The four-CTA register path covers 32 KiB. Larger messages get sixteen
    CTAs, whose register path covers 128 KiB. Each geometry needs its own
    payloads AND counters: differently sized graphs may advance at different
    rates across ranks, so changing geometry on a shared inbox is unsafe.
    """
    if num_blocks == 0 or autotune:
        small_cap = min(max_bytes, 32 * 1024)
        geometries = [(small_cap, 4)]
        if max_bytes > small_cap:
            geometries.append((max_bytes, 16))
    else:
        geometries = [(max_bytes, num_blocks)]
    if autotune:
        # Append candidates after the auto regions so first-match lookup
        # still selects the legacy policy for every untuned message.
        caps = {blocks: cap for cap, blocks in geometries}
        for size, choices in RING4_CANDIDATES.items():
            if size <= max_bytes:
                for blocks, _ in choices:
                    caps[blocks] = max(caps.get(blocks, 0), size)
        geometries = [(cap, blocks) for blocks, cap in caps.items()]
    regions = []
    end = 0
    for capacity, blocks in geometries:
        size = ring4_workspace_size(capacity, blocks, tagged_packets)
        # Keep flags 128-byte aligned and payload vector accesses 16-byte aligned.
        offset = (end + 127) // 128 * 128
        regions.append(Ring4WorkspaceRegion(capacity, blocks, offset, size))
        end = offset + size
    return tuple(regions)


def ring4_region_for_bytes(
    regions: Sequence[Ring4WorkspaceRegion], nbytes: int
) -> Ring4WorkspaceRegion:
    """Select by host-known tensor size, without GPU state or allocation."""
    if nbytes > 0:
        for region in regions:
            if nbytes <= region.max_bytes:
                return region
    raise ValueError(f"Ring4 message size {nbytes} is outside the workspace plan")
