"""CPU contracts of the SM70 FP16 PLE fusion bundle."""

import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch

from sglang.kernels.ops.elementwise import qwen4_gate
from sglang.kernels.ops.mamba import qwen4_short_conv
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeKernel:
    def __init__(self, calls):
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


class TestSm70PleFusions(CustomTestCase):
    def test_ple_gather_grid_caps_small_and_large_batches(self):
        self.assertEqual(qwen4_exp._ple_gather_grid(1), 1)
        self.assertEqual(qwen4_exp._ple_gather_grid(8), 8)
        self.assertEqual(qwen4_exp._ple_gather_grid(512), 8)
        self.assertEqual(qwen4_exp._ple_gather_grid(513), 32)
        self.assertEqual(qwen4_exp._ple_gather_grid(4096), 32)
        self.assertEqual(qwen4_exp._ple_gather_grid(4097), 48)
        self.assertEqual(qwen4_exp._ple_gather_grid(200000), 48)

    def test_gather_forwards_capped_grid_and_row_count(self):
        """The gather launches a capped grid and forwards the full row count."""
        rows, dim = 32, 64
        table = torch.randn(rows, dim, dtype=torch.bfloat16, device="cpu")
        ids = torch.tensor(
            [-1, 0, 5, rows, 7, 31, 2, 3], dtype=torch.int64, device="cpu"
        )
        out = torch.empty(ids.numel(), dim, dtype=torch.bfloat16, device="cpu")
        # Fake the Triton launcher; assert the model helper computes the
        # capped grid and forwards the row count.
        calls = []
        with patch.object(
            qwen4_exp,
            "_gather_ple_embedding_from_pinned_kernel",
            _FakeKernel(calls),
        ):
            fake = SimpleNamespace(
                embedding_dim=dim,
                weight=table,
                _file_prefetcher=None,
                shard_indices=SimpleNamespace(
                    org_vocab_start_index=4,
                    org_vocab_end_index=8,
                ),
                _block_d=64,
            )
            qwen4_exp.Qwen4ExpPinnedHostEmbedding.gather(fake, ids, out=out)
        grid, args, kwargs = calls[0]
        self.assertEqual(grid, (8,))
        self.assertEqual(args[0], table.data_ptr())
        self.assertEqual(args[3], ids.numel())
        self.assertEqual(kwargs["embedding_dim"], dim)
        self.assertEqual(kwargs["num_warps"], 4)
        self.assertEqual(kwargs["tp_vocab_start"], 4)
        self.assertEqual(kwargs["tp_vocab_end"], 8)

    def test_gate_reduce_fp16_is_gated_to_sm70(self):
        k = torch.empty(2, 4, 2560, dtype=torch.float16)
        q = torch.empty_like(k)
        v = torch.empty(2, 2560, dtype=torch.float16)
        with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda:
            cuda.return_value = True
            with patch.object(
                qwen4_gate, "_sm70_fp16_gate_enabled", lambda tensor: True
            ):
                self.assertTrue(qwen4_gate.can_fuse_qwen4_gate_reduce(k, q, v))
                k2 = torch.empty(2, 4, 2048, dtype=torch.float16)
                q2 = torch.empty_like(k2)
                v2 = torch.empty(2, 2048, dtype=torch.float16)
                self.assertTrue(qwen4_gate.can_fuse_qwen4_gate_reduce(k2, q2, v2))
                # Wrong HC count / hidden width / dtype are rejected.
                self.assertFalse(
                    qwen4_gate.can_fuse_qwen4_gate_reduce(
                        torch.empty(2, 3, 2560, dtype=torch.float16),
                        q,
                        v,
                    )
                )
                self.assertFalse(
                    qwen4_gate.can_fuse_qwen4_gate_reduce(
                        torch.empty(2, 4, 1536, dtype=torch.float16),
                        torch.empty(2, 4, 1536, dtype=torch.float16),
                        torch.empty(2, 1536, dtype=torch.float16),
                    )
                )
            with patch.object(
                qwen4_gate, "_sm70_fp16_gate_enabled", lambda tensor: False
            ):
                self.assertFalse(qwen4_gate.can_fuse_qwen4_gate_reduce(k, q, v))
        kb = torch.empty(2, 4, 2560, dtype=torch.bfloat16)
        qb = torch.empty_like(kb)
        vb = torch.empty(2, 2560, dtype=torch.bfloat16)
        with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda:
            cuda.return_value = True
            with patch.object(
                qwen4_gate, "_sm70_fp16_gate_enabled", lambda tensor: False
            ):
                self.assertTrue(qwen4_gate.can_fuse_qwen4_gate_reduce(kb, qb, vb))

    def test_gate_reduce_forwards_hidden_width_and_grid(self):
        calls = []
        with (
            patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda,
            patch.object(qwen4_gate, "_sm70_fp16_gate_enabled", lambda tensor: True),
            patch.object(
                qwen4_gate, "_qwen4_gate_reduce_kernel", _FakeKernel(calls)
            ),
        ):
            cuda.return_value = True
            for hidden in (2560, 2048):
                k = torch.empty(3, 4, hidden, dtype=torch.float16)
                q = torch.empty_like(k)
                v = torch.empty(3, hidden, dtype=torch.float16)
                out = qwen4_gate.fused_qwen4_gate_reduce(k, q, v)
                self.assertEqual(tuple(out.shape), (3, 4, hidden))
                grid, args, kwargs = calls[-1]
                self.assertEqual(grid, (12,))
                self.assertIs(args[0], k)
                self.assertIs(args[1], q)
                self.assertIs(args[2], v)
                self.assertIs(args[3], out)
                self.assertEqual(kwargs["HIDDEN_SIZE"], hidden)
                self.assertEqual(kwargs["HC_COUNT"], 4)
                self.assertEqual(kwargs["BLOCK_SIZE"], 4096 if hidden == 2560 else 2048)

    def test_ple_forward_uses_gate_reduce_for_fp16_decode_and_verify(self):
        calls = []

        def fake_gate_reduce(k, q, v):
            calls.append((k.shape, q.shape, v.shape))
            return torch.zeros_like(k)

        hidden_size, hc, tokens = 2560, 4, 2

        class FakeEmbedding:
            enable_ple_fusion = True

            def __call__(self, batch, forward_batch):
                return torch.zeros(tokens, hidden_size)

        for target_verify in (False, True):
            with self.subTest(target_verify=target_verify):
                calls.clear()
                layer = SimpleNamespace(
                    _prefetch_state=None,
                    ple_embedding=FakeEmbedding(),
                    key_proj=lambda e: (
                        torch.zeros(tokens, hc, hidden_size),
                        None,
                    ),
                    value_proj=lambda e: (torch.zeros(tokens, hidden_size), None),
                    hidden_size=hidden_size,
                    hc_count=hc,
                    _apply_ple_norm=lambda norm, x: x,
                    norm_key=None,
                    norm_query=None,
                    norm_conv=None,
                    _short_conv=lambda x, fb, b: torch.zeros_like(x),
                    layer_id=0,
                    conv1d=SimpleNamespace(
                        weight=torch.empty(hc * hidden_size, 1, 2)
                    ),
                    short_conv_dilation=1,
                )
                batch = SimpleNamespace(
                    processed_tokens=tokens,
                    physical_tokens=tokens,
                    use_decode_fast_path=not target_verify,
                    mode=SimpleNamespace(
                        is_target_verify=lambda: target_verify,
                    ),
                    valid_tokens=torch.ones(tokens, dtype=torch.bool),
                    state_indices=torch.zeros(1, dtype=torch.int64),
                    row_width=1,
                )
                forward_batch = SimpleNamespace()
                hidden = torch.zeros(tokens, hc * hidden_size)
                short_conv = SimpleNamespace(
                    view_layer_id=0,
                    view=SimpleNamespace(
                        layer_cache=lambda i: torch.empty(1),
                        layer_intermediate_cache=lambda i: None,
                    ),
                )
                pool = SimpleNamespace(
                    layer_router=SimpleNamespace(read=lambda lid, part: short_conv)
                )
                with (
                    patch.object(
                        qwen4_gate,
                        "can_fuse_qwen4_gate_reduce",
                        lambda k, q, v: True,
                    ),
                    patch.object(
                        qwen4_gate,
                        "fused_qwen4_gate_reduce",
                        fake_gate_reduce,
                    ),
                    patch.object(
                        qwen4_short_conv,
                        "can_fuse_qwen4_verify_conv",
                        lambda *a: False,
                    ),
                    patch.object(qwen4_exp, "get_token_to_kv_pool", lambda: pool),
                ):
                    out = qwen4_exp.Qwen4ExpPLELayer.forward(
                        layer, hidden, forward_batch, batch
                    )
                self.assertEqual(tuple(out.shape), (tokens, hc * hidden_size))
                self.assertEqual(
                    calls, [((tokens, hc, hidden_size),) * 2 + ((tokens, hidden_size),)]
                )


    def test_verify_conv_fp16_gate_and_kernel_dispatch(self):
        x = torch.empty(12, 64, dtype=torch.float16)
        residual = torch.empty_like(x)
        weight = torch.empty(64, 1, 4, dtype=torch.float16)
        state = torch.empty(4, 64, 9, dtype=torch.float16)
        state_indices = torch.tensor([1, 3, 5], dtype=torch.int64)
        valid = torch.ones(12, dtype=torch.bool)
        intermediate = torch.empty(4, 4, 64, 9, dtype=torch.float16)
        with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda:
            cuda.return_value = True
            self.assertTrue(
                qwen4_short_conv.can_fuse_qwen4_verify_conv(
                    x,
                    residual,
                    weight,
                    state,
                    state_indices,
                    valid,
                    4,
                    3,
                    intermediate,
                )
            )
            self.assertFalse(
                qwen4_short_conv.can_fuse_qwen4_verify_conv(
                    x,
                    residual,
                    weight,
                    state,
                    state_indices,
                    valid,
                    4,
                    2,
                    intermediate,
                )
            )
            self.assertFalse(
                qwen4_short_conv.can_fuse_qwen4_verify_conv(
                    x,
                    torch.empty_like(x, dtype=torch.bfloat16),
                    weight,
                    state,
                    state_indices,
                    valid,
                    4,
                    3,
                    intermediate,
                )
            )
            self.assertFalse(
                qwen4_short_conv.can_fuse_qwen4_verify_conv(
                    x,
                    residual,
                    torch.empty(64, 1, 4, dtype=torch.float32),
                    state,
                    state_indices,
                    valid,
                    4,
                    3,
                    intermediate,
                )
            )
            self.assertFalse(
                qwen4_short_conv.can_fuse_qwen4_verify_conv(
                    x,
                    residual,
                    weight,
                    state,
                    state_indices,
                    valid,
                    4,
                    3,
                    torch.empty(4, 4, 64, 9, dtype=torch.float64),
                )
            )

        calls = []
        with (
            patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock) as cuda,
            patch.object(
                qwen4_short_conv,
                "_qwen4_verify_conv_prepare_kernel",
                _FakeKernel(calls),
            ),
            patch.object(
                qwen4_short_conv,
                "_qwen4_verify_conv_finish_kernel",
                _FakeKernel(calls),
            ),
            patch.object(
                qwen4_short_conv.torch.nn.functional,
                "conv1d",
                lambda conv_input, w, dilation, groups: torch.empty(
                    3, 64, 4, dtype=conv_input.dtype
                ),
            ),
        ):
            cuda.return_value = True
            out = qwen4_short_conv.fused_qwen4_verify_conv(
                x,
                residual,
                weight,
                state,
                state_indices,
                valid,
                4,
                3,
                intermediate,
            )
        self.assertEqual(tuple(out.shape), (12, 64))
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(len(calls), 2)
        prepare_grid, prepare_args, prepare_kwargs = calls[0]
        self.assertEqual(prepare_grid, (3, 9))
        self.assertEqual(prepare_kwargs["CHANNELS"], 64)
        self.assertEqual(prepare_kwargs["WIDTH"], 4)
        self.assertEqual(prepare_kwargs["STATE_LEN"], 9)
        self.assertTrue(prepare_kwargs["HAS_INTERMEDIATE"])
        finish_grid, finish_args, finish_kwargs = calls[1]
        self.assertEqual(finish_grid, (3,))
        self.assertEqual(finish_kwargs["CHANNELS"], 64)
        self.assertEqual(finish_kwargs["WIDTH"], 4)


if __name__ == "__main__":
    unittest.main()
