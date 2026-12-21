"""CPU contracts and local-GPU checks for pair-sharded FP16 HC mix."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.kernels.ops.gemm import sm70_dense_gemv, sm70_hc_pair_sharded as pair
from sglang.srt.environ import envs
from sglang.srt.layers.hyperconnection import GatedResidual
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _CudaTensor:
    def __init__(
        self, *shape, dtype=torch.float16, contiguous=True, offset=0
    ):
        self.shape = torch.Size(shape)
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = True
        self.device = torch.device("cuda", 0)
        self._contiguous = contiguous
        self._ptr = 1 << 20 | offset

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr


def _on_sm70(sm70: bool = True):
    return patch.object(sm70_dense_gemv, "_is_sm70_index", lambda index: sm70)


class TestSm70HcPairSharded(CustomTestCase):
    def test_mix_supported_requires_env_half_weights_and_fp16(self):
        x = _CudaTensor(4, 10240)
        down = _CudaTensor(320, 5120)
        up = _CudaTensor(5120, 320)
        inject = _CudaTensor(4, 10240)
        with _on_sm70():
            self.assertFalse(pair.mix_supported(x, down, up, inject))
            with envs.SGLANG_SM70_PAIR_SHARDED_HC.override(True):
                self.assertTrue(pair.mix_supported(x, down, up, inject))
                rejected = {
                    "full down": pair.mix_supported(
                        x, _CudaTensor(320, 10240), up, inject
                    ),
                    "bf16": pair.mix_supported(
                        _CudaTensor(4, 10240, dtype=torch.bfloat16),
                        down,
                        up,
                        inject,
                    ),
                    "misaligned": pair.mix_supported(
                        _CudaTensor(4, 10240, offset=2), down, up, inject
                    ),
                    "bad inject": pair.mix_supported(
                        x, down, up, _CudaTensor(4, 10240, dtype=torch.bfloat16)
                    ),
                    "bad up": pair.mix_supported(
                        x, down, _CudaTensor(10240, 320), inject
                    ),
                }
                for label, accepted in rejected.items():
                    self.assertFalse(accepted, label)
        with _on_sm70(False), envs.SGLANG_SM70_PAIR_SHARDED_HC.override(True):
            self.assertFalse(pair.mix_supported(x, down, up, inject))

    def test_pair_mix_small_rows_calls_kernels_and_two_pair_reductions(self):
        calls = []

        class FakeModule:
            def down_partial(self, x, w, out, side):
                calls.append(("down", tuple(x.shape), side))
                out.fill_(3)

            def post(self, down_sum, x, inject, down_silu, partials):
                calls.append(("post", tuple(down_sum.shape), tuple(partials.shape)))

            def up_partial(self, down_silu, w, x, out, side):
                calls.append(("up", tuple(down_silu.shape), side))
                out.fill_(5)

        class FakeGroup:
            def __init__(self):
                self.packed = []

            def all_reduce(self, t):
                self.packed.append(t.clone())
                return t

        rows = 4
        x = torch.zeros(rows, pair.ROW_SIZE, dtype=torch.float16)
        down = torch.zeros(pair.LOWRANK, pair.HALF_ROW, dtype=torch.float16)
        up = torch.zeros(pair.HALF_ROW, pair.LOWRANK, dtype=torch.float16)
        inject = torch.zeros(pair.HC_COUNT, pair.ROW_SIZE, dtype=torch.float16)
        group = FakeGroup()
        with patch.object(pair, "_module", lambda: FakeModule()):
            mixed, partials = pair.pair_mix(
                x, down, up, inject, 1, 2, side=1, pair_idx=1, group=group
            )
        self.assertEqual(tuple(mixed.shape), (rows, pair.HIDDEN_SIZE))
        self.assertEqual(tuple(partials.shape), (rows, 8, 4))
        self.assertEqual(
            calls,
            [
                ("down", (rows, pair.ROW_SIZE), 1),
                ("post", (rows, pair.LOWRANK), (rows, 8, 4)),
                ("up", (rows, pair.LOWRANK), 1),
            ],
        )
        self.assertEqual(
            [tuple(t.shape) for t in group.packed],
            [(2, rows, pair.LOWRANK), (2, rows, pair.HIDDEN_SIZE)],
        )
        self.assertTrue((group.packed[0][1] == 3).all())
        self.assertTrue((group.packed[0][0] == 0).all())
        self.assertTrue((group.packed[1][1] == 5).all())
        self.assertTrue((group.packed[1][0] == 0).all())

    def test_ipc_skips_packing_and_fuses_small_down(self):
        from unittest.mock import Mock

        ptrs = (128, 256)
        comm = SimpleNamespace(
            disabled=False, device=torch.device("cpu"), hc_pair_workspace=ptrs
        )
        group = SimpleNamespace(ca_comm=comm, all_reduce=Mock(return_value=None))
        module = Mock()
        weights = (
            torch.empty(320, 5120, dtype=torch.float16),
            torch.empty(5120, 320, dtype=torch.float16),
            torch.empty(4, 10240, dtype=torch.float16),
        )
        with (
            patch.object(pair, "_module", return_value=module),
            patch.object(pair, "hc_pair_reduce", side_effect=lambda t, ws: t) as reduce,
        ):
            for rows in (5, 9):
                x = torch.zeros(rows, pair.ROW_SIZE, dtype=torch.float16)
                pair.pair_mix(x, *weights, 0, 0, 0, 0, group)
        group.all_reduce.assert_not_called()
        module.post.assert_not_called()
        module.post_ipc.assert_called_once()
        self.assertEqual(module.post_ipc.call_args.args[-2:], ptrs)
        self.assertEqual(
            [(tuple(c.args[0].shape), c.args[1]) for c in reduce.call_args_list],
            [((5, 2560), ptrs), ((9, 320), ptrs), ((9, 2560), ptrs)],
        )

    def test_pair_mix_medium_rows_uses_half_weight_matmul(self):
        class FakeGroup:
            def __init__(self):
                self.shapes = []

            def all_reduce(self, t):
                self.shapes.append(tuple(t.shape))
                return t

        rows = 16
        x = torch.randn(rows, pair.ROW_SIZE, dtype=torch.float16)
        down = torch.randn(pair.LOWRANK, pair.HALF_ROW, dtype=torch.float16)
        up = torch.randn(pair.HALF_ROW, pair.LOWRANK, dtype=torch.float16)
        inject = torch.randn(pair.HC_COUNT, pair.ROW_SIZE, dtype=torch.float16)
        group = FakeGroup()
        mixed, partials = pair.pair_mix(
            x, down, up, inject, 1, 2, side=0, pair_idx=1, group=group
        )
        self.assertEqual(tuple(mixed.shape), (rows, pair.HIDDEN_SIZE))
        self.assertIsNone(partials)
        self.assertEqual(
            group.shapes,
            [(2, rows, pair.LOWRANK), (2, rows, pair.HIDDEN_SIZE)],
        )

    def test_shard_weights_slices_by_ring_position_and_opens_partner(self):
        full_down = torch.arange(pair.LOWRANK * pair.ROW_SIZE, dtype=torch.float32)
        full_down = full_down.to(torch.float16).view(pair.LOWRANK, pair.ROW_SIZE)
        full_up = torch.arange(pair.ROW_SIZE * pair.LOWRANK, dtype=torch.float32)
        full_up = full_up.to(torch.float16).view(pair.ROW_SIZE, pair.LOWRANK)

        opened = []

        class FakeIPC:
            def batch_get_handles(self, ptrs):
                return [([10, 11], 0), ([20, 21], 0)]

            def batch_open_handles(self, handles):
                opened.append(handles)
                return [111, 222]

        class FakeGroup:
            def __init__(self, rank):
                self.rank_in_group = rank

            def all_gather_object(self, obj):
                return [
                    [["handle", 0]],
                    [["handle", 1]],
                    [["handle", 2]],
                    [["handle", 3]],
                ]

        order = (0, 1, 2, 3)
        with (
            patch.object(pair, "_ipc_manager", lambda: FakeIPC()),
            patch.object(torch.cuda, "device", lambda dev: contextlib.nullcontext()),
        ):
            for rank, side, partner, pair_idx in (
                (1, 1, 0, 0),
                (2, 0, 3, 1),
            ):
                opened.clear()
                (
                    half_down,
                    half_up,
                    peer_down,
                    peer_up,
                    got_side,
                    got_pair,
                ) = pair.shard_weights(
                    full_down, full_up, FakeGroup(rank), rank, order
                )
                c0 = side * pair.HALF_ROW
                c1 = c0 + pair.HALF_ROW
                self.assertTrue(torch.equal(half_down, full_down[:, c0:c1]))
                self.assertTrue(torch.equal(half_up, full_up[c0:c1, :]))
                self.assertEqual((peer_down, peer_up), (111, 222))
                self.assertEqual(got_side, side)
                self.assertEqual(got_pair, pair_idx)
                self.assertEqual(opened, [[["handle", partner]]])

    def test_post_load_shards_weights_and_w8a16_yields(self):
        old_wd = SimpleNamespace(
            data=torch.empty(0),
            dtype=torch.float16,
            is_cuda=True,
            device=torch.device("cuda", 0),
            shape=torch.Size((pair.LOWRANK, pair.ROW_SIZE)),
        )
        old_wu = SimpleNamespace(
            data=torch.empty(0),
            dtype=torch.float16,
            is_cuda=True,
            device=torch.device("cuda", 0),
            shape=torch.Size((pair.ROW_SIZE, pair.LOWRANK)),
        )
        w_down = SimpleNamespace(weight=old_wd)
        w_up = SimpleNamespace(weight=old_wu)
        inject = SimpleNamespace(weight=_CudaTensor(4, 10240))
        layer = SimpleNamespace(
            _sm70_pair_sharded=False,
            _sm70_pair_peer_down_ptr=0,
            _sm70_pair_peer_up_ptr=0,
            _sm70_pair_side=0,
            _sm70_pair_idx=0,
            _sm70_mix=True,
            _sm70_has_inject=True,
            hc_count=4,
            hidden_size=2560,
            config=SimpleNamespace(hc_lowrank=320, params_dtype=torch.float16),
            input_mix_weight_down=w_down,
            input_mix_weight_up=w_up,
            block_inject_weight=inject,
        )
        half_down = torch.empty(pair.LOWRANK, pair.HALF_ROW, dtype=torch.float16)
        half_up = torch.empty(pair.HALF_ROW, pair.LOWRANK, dtype=torch.float16)
        group = SimpleNamespace(world_size=4, rank_in_group=1)
        with (
            envs.SGLANG_SM70_PAIR_SHARDED_HC.override(True),
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(torch.cuda, "get_device_capability", lambda: (7, 0)),
            patch.object(
                pair,
                "shard_weights",
                lambda *args: (half_down, half_up, 11, 22, 1, 0),
            ),
            patch.object(pair, "preinit_scratch", lambda device: None),
            patch("sglang.srt.distributed.get_tp_group", lambda: group),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                lambda: SimpleNamespace(tp_size=4, attn_tp_size=4, pp_size=1),
            ),
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                lambda: False,
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                lambda: SimpleNamespace(is_none=lambda: True),
            ),
        ):
            GatedResidual._sm70_pair_sharded_hc_post_load(layer)
            self.assertTrue(layer._sm70_pair_sharded)
            self.assertEqual(w_down.weight.data_ptr(), half_down.data_ptr())
            self.assertEqual(w_up.weight.data_ptr(), half_up.data_ptr())
            self.assertEqual(
                (
                    layer._sm70_pair_peer_down_ptr,
                    layer._sm70_pair_peer_up_ptr,
                    layer._sm70_pair_side,
                    layer._sm70_pair_idx,
                ),
                (11, 22, 1, 0),
            )
            self.assertEqual(old_wd.data.numel(), 0)
            self.assertEqual(old_wu.data.numel(), 0)
            before = w_down.weight
            GatedResidual._sm70_w8a16_post_load(layer)
            self.assertIs(w_down.weight, before)

    def test_mix_routes_pair_sharded_and_drops_single_row_partials(self):
        down = SimpleNamespace(weight=_CudaTensor(320, 5120))
        up = SimpleNamespace(weight=_CudaTensor(5120, 320))
        inject = SimpleNamespace(weight=_CudaTensor(4, 10240))
        layer = SimpleNamespace(
            hc_count=4,
            hidden_size=2560,
            params_dtype=torch.float16,
            config=SimpleNamespace(hc_per_branch_norm=True),
            _sm70_mix=True,
            _sm70_pair_sharded=True,
            _sm70_pair_peer_down_ptr=7,
            _sm70_pair_peer_up_ptr=8,
            _sm70_pair_side=1,
            _sm70_pair_idx=0,
            _sm70_mix_supported=lambda x: False,
            _sm70_has_inject=True,
            _gate_stream=None,
            input_mix_weight_down=down,
            input_mix_weight_up=up,
            block_inject_weight=inject,
        )
        calls = []

        def fake_pair_mix(*args):
            calls.append(args)
            rows = args[0].shape[0]
            return (
                torch.zeros(rows, 2560, dtype=torch.float16),
                torch.zeros(rows, 8, 4, dtype=torch.float32),
            )

        group = object()
        with (
            patch.object(pair, "pair_mix", fake_pair_mix),
            patch("sglang.srt.distributed.get_tp_group", lambda: group),
        ):
            for rows in (4, 1):
                hyper = torch.zeros(rows, 10240, dtype=torch.float16)
                normed = torch.zeros_like(hyper)
                mixed, residuals = GatedResidual.mix(
                    layer, hyper, normalized_input=normed
                )
                self.assertEqual(tuple(mixed.shape), (rows, 2560))
                self.assertIs(residuals[0], hyper)
                self.assertIs(residuals[1], normed)
                self.assertEqual(residuals[2] is None, rows == 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][4:9], (7, 8, 1, 0, group))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_pair_kernels_numeric_and_gather_on_gpu(self):
        torch.manual_seed(0)
        dev = "cuda"
        module = pair._module()
        w_down = (
            torch.randn(pair.LOWRANK, pair.ROW_SIZE, device=dev, dtype=torch.float16)
            * 0.02
        ).contiguous()
        w_up = (
            torch.randn(pair.ROW_SIZE, pair.LOWRANK, device=dev, dtype=torch.float16)
            * 0.02
        ).contiguous()
        inject = (
            torch.randn(4, pair.ROW_SIZE, device=dev, dtype=torch.float16) * 0.02
        ).contiguous()
        halves = []
        for side in (0, 1):
            c0 = side * pair.HALF_ROW
            c1 = c0 + pair.HALF_ROW
            halves.append((w_down[:, c0:c1].contiguous(), w_up[c0:c1, :].contiguous()))
        rows = 4
        x = (
            torch.randn(rows, pair.ROW_SIZE, device=dev, dtype=torch.float16) * 0.5
        ).contiguous()
        down_parts = []
        for side in (0, 1):
            out = torch.empty((rows, pair.LOWRANK), dtype=torch.float16, device=dev)
            module.down_partial(x, halves[side][0], out, side)
            down_parts.append(out)
        down_sum = (down_parts[0].float() + down_parts[1].float()).half()
        down_silu = torch.empty_like(down_sum)
        partials = torch.empty((rows, 8, 4), dtype=torch.float32, device=dev)
        module.post(down_sum, x, inject, down_silu, partials)
        up_parts = []
        for side in (0, 1):
            out = torch.empty((rows, pair.HIDDEN_SIZE), dtype=torch.float16, device=dev)
            module.up_partial(down_silu, halves[side][1], x, out, side)
            up_parts.append(out)
        mixed = (up_parts[0].float() + up_parts[1].float()).half()
        ref = torch.nn.functional.silu(
            torch.nn.functional.linear(x, w_down) / 4
        )
        gate = torch.sigmoid(torch.nn.functional.linear(ref, w_up))
        ref = (
            gate.view(rows, 4, pair.HIDDEN_SIZE)
            * x.view(rows, 4, pair.HIDDEN_SIZE)
        ).mean(dim=1)
        rel = (mixed.float() - ref.float()).abs().max().item() / (
            ref.float().abs().max().item() + 1e-6
        )
        self.assertLess(rel, 0.02)
        scratch_d = torch.empty_like(w_down)
        scratch_u = torch.empty_like(w_up)
        for side in (0, 1):
            peer = 1 - side
            module.gather_weights(
                halves[side][0],
                halves[side][1],
                scratch_d,
                scratch_u,
                halves[peer][0].data_ptr(),
                halves[peer][1].data_ptr(),
                side,
            )
            self.assertTrue(torch.equal(scratch_d, w_down))
            self.assertTrue(torch.equal(scratch_u, w_up))


if __name__ == "__main__":
    unittest.main()
