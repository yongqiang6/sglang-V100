"""Derived topology invariants for the two matching rounds on a four-GPU cycle."""

import itertools
import unittest

from sglang.srt.distributed.device_communicators.ring4_utils import (
    RING4_CANDIDATES,
    ring4_partners,
    ring4_winner,
    ring4_region_for_bytes,
    ring4_workspace_regions,
    ring4_workspace_size,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRing4Topology(CustomTestCase):
    def test_rounds_use_only_cycle_edges_and_include_every_rank(self):
        # A diagonal second-round partner still computes a sum, but defeats
        # neighbor-only access. Check both the sum's provenance and its edges.
        for order in itertools.permutations(range(4)):
            edges = {frozenset((order[i], order[(i + 1) % 4])) for i in range(4)}
            rounds = [ring4_partners(rank, order) for rank in range(4)]
            actual_edges = set()
            for rank, (first, second) in enumerate(rounds):
                self.assertEqual(rounds[first][0], rank)
                self.assertEqual(rounds[second][1], rank)
                actual_edges.add(frozenset((rank, first)))
                actual_edges.add(frozenset((rank, second)))
                sources = [rank, first, second, rounds[second][0]]
                self.assertEqual(sorted(sources), [0, 1, 2, 3])
            self.assertEqual(actual_edges, edges)

    def test_invalid_cycle_is_rejected(self):
        for order in ((0, 1, 2), (0, 1, 1, 3), (0, 1, 2, 4)):
            with self.assertRaises(ValueError):
                ring4_partners(0, order)
        with self.assertRaises(ValueError):
            ring4_partners(4, (0, 1, 2, 3))

    def test_workspace_limits_preserve_vector_and_flag_alignment(self):
        for cap in (16, 5120, 20480, 81920, 128 * 1024, 16 * 1024 * 1024):
            for tagged in (False, True):
                size = ring4_workspace_size(cap, tagged_packets=tagged)
                # Metadata must not overlap either bank's encoded payloads.
                counter_bytes = 8 if tagged else 4
                metadata_begin = size - (4 * 128 + counter_bytes) * 4
                self.assertEqual(metadata_begin % 128, 0)
                self.assertGreaterEqual(metadata_begin, (12 if tagged else 8) * cap)
                self.assertLess(metadata_begin, (12 if tagged else 8) * cap + 128)
        for cap in (0, -16, 15, 17, 16 * 1024 * 1024 + 16):
            with self.assertRaises(ValueError):
                ring4_workspace_size(cap)

    def test_auto_geometry_covers_register_capacity_and_keeps_small_messages_small(
        self,
    ):
        """One and several requests must not force each other onto slow geometry."""
        regions = ring4_workspace_regions(128 * 1024, num_blocks=0)
        for nbytes in range(16, 128 * 1024 + 1, 16):
            region = ring4_region_for_bytes(regions, nbytes)
            self.assertEqual(region.num_blocks, 4 if nbytes <= 32 * 1024 else 16)
            self.assertLessEqual(nbytes, region.num_blocks * 128 * 16 * 4)
            self.assertLessEqual(nbytes, region.max_bytes)
        for nbytes in (0, -16, 128 * 1024 + 16):
            with self.assertRaises(ValueError):
                ring4_region_for_bytes(regions, nbytes)

    def test_auto_regions_do_not_alias_payloads_flags_or_counters(self):
        """Changing CTA ownership cannot reuse another geometry's in-flight inbox."""
        for tagged in (False, True):
            for cap in (16, 32768, 32784, 131072, 16 * 1024 * 1024):
                regions = ring4_workspace_regions(cap, 0, tagged)
                previous_end = 0
                for region in regions:
                    self.assertEqual(region.offset % 128, 0)
                    self.assertGreaterEqual(region.offset, previous_end)
                    payload_end = (
                        region.offset + (12 if tagged else 8) * region.max_bytes
                    )
                    counter_bytes = 8 if tagged else 4
                    counter_end = region.offset + region.size_bytes
                    counter_begin = counter_end - region.num_blocks * counter_bytes
                    flags_begin = counter_begin - 4 * region.num_blocks * 128
                    self.assertEqual(flags_begin % 128, 0)
                    self.assertGreaterEqual(flags_begin, payload_end)
                    self.assertLess(flags_begin, payload_end + 128)
                    previous_end = counter_end
                # A small communicator must not allocate or precompile a large lane.
                self.assertEqual(len(regions), 1 if cap <= 32768 else 2)
                self.assertEqual(ring4_region_for_bytes(regions, cap).max_bytes, cap)

    def test_autotune_isolates_cta_ownership_and_preserves_auto_fallback(self):
        for cap in (16, 5120, 32784, 81920, 131072, 262144):
            for tagged in (False, True):
                regions = ring4_workspace_regions(cap, 4, tagged, autotune=True)
                baseline = ring4_workspace_regions(cap, 0, tagged)
                self.assertEqual(regions[: len(baseline)], baseline)
                by_blocks = {r.num_blocks: r for r in regions}
                self.assertEqual(len(by_blocks), len(regions))
                end = 0
                for region in regions:
                    self.assertGreaterEqual(region.offset, end)
                    self.assertEqual(region.offset % 128, 0)
                    end = region.offset + region.size_bytes
                for size, choices in RING4_CANDIDATES.items():
                    if size > cap:
                        continue
                    for blocks, tiles in choices:
                        self.assertLessEqual(size, by_blocks[blocks].max_bytes)
                        self.assertLessEqual(size, blocks * tiles * 128 * 16)
                        self.assertIn(tiles, (1, 2, 3, 4))

    def test_autotune_scores_slowest_rank_before_median(self):
        times = [
            [[12, 2, 2], [6, 6, 6]],
            [[2, 14, 2], [6, 6, 6]],
            [[2, 2, 13], [6, 6, 7]],
            [[2, 2, 2], [6, 6, 6]],
        ]
        self.assertEqual(ring4_winner(times), (1, [13, 6]))
        self.assertEqual(ring4_winner([[[4], [4]]] * 4), (0, [4, 4]))

    def test_fixed_geometry_preserves_the_existing_workspace_layout(self):
        """The auto sentinel must leave explicit CTA overrides and offsets intact."""
        for blocks in range(1, 17):
            for tagged in (False, True):
                (region,) = ring4_workspace_regions(131072, blocks, tagged)
                self.assertEqual(region.offset, 0)
                self.assertEqual(region.num_blocks, blocks)
                self.assertEqual(region.max_bytes, 131072)
                self.assertEqual(
                    region.size_bytes, ring4_workspace_size(131072, blocks, tagged)
                )
        for blocks in (-1, 17):
            with self.assertRaises(ValueError):
                ring4_workspace_regions(131072, blocks)


if __name__ == "__main__":
    unittest.main()
