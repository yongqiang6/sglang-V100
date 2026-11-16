"""Derived topology invariants for the two matching rounds on a four-GPU cycle."""

import itertools
import unittest

from sglang.srt.distributed.device_communicators.ring4_utils import (
    ring4_partners,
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


if __name__ == "__main__":
    unittest.main()
