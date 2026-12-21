from functools import lru_cache
from typing import Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported
from sglang.srt.layers.hc_mix_flydsl import (
    flydsl_hc_mix_supported,
    flydsl_hc_mix_weights_supported,
    weight_cache_key,
)
from sglang.srt.environ import envs


@lru_cache(None)
def _hc_gate_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__(config, use_mix, use_combine, role)
        self._sm70_pair_sharded = False
        self._sm70_pair_peer_down_ptr = 0
        self._sm70_pair_peer_up_ptr = 0
        self._sm70_pair_side = 0
        self._sm70_pair_idx = 0

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                dtype=config.params_dtype,
            )
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None
            # Resolved on the first mix(), once the weights are final.
            self._mix_flydsl_ok = None
            self._mix_flydsl_weights = None
            self._mix_flydsl_weight_key = None

        self._gate_stream = None
        # V100: native mix kernels at decode/verify rows; with a split combine,
        # mix() also returns the inject-gate partials that combine() consumes.
        self._sm70_mix = (
            use_mix
            and self.hc_count == 4
            and self.hidden_size == 2560
            and config.hc_lowrank == 320
            and config.params_dtype == torch.float16
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (7, 0)
        )
        self._sm70_inject_gate = False
        self._sm70_has_inject = bool(use_combine)
        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
            self._sm70_inject_gate = self._sm70_mix and self._split_combine_ok
            if (
                self.hc_count == 4
                and self.hidden_size == 2560
                and config.hc_per_branch_norm
                and config.params_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] == 10
            ):
                # Create before graph capture; all layers on a device share it.
                self._gate_stream = _hc_gate_stream(torch.cuda.current_device())

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)

    def _sm70_pair_sharded_hc_post_load(self) -> None:
        if self._sm70_pair_sharded:
            return
        if not envs.SGLANG_SM70_PAIR_SHARDED_HC.get():
            return
        from sglang.kernels.ops.gemm import sm70_hc_pair_sharded as pair

        if not (
            self._sm70_mix
            and self.hc_count == 4
            and self.hidden_size == 2560
            and self.config.hc_lowrank == 320
            and self.config.params_dtype == torch.float16
            and self._sm70_has_inject
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (7, 0)
        ):
            return
        w_down = self.input_mix_weight_down
        w_up = self.input_mix_weight_up
        old_wd, old_wu = w_down.weight, w_up.weight
        inject = self.block_inject_weight.weight
        if (
            old_wd.dtype != torch.float16
            or old_wu.dtype != torch.float16
            or not old_wd.is_cuda
            or not old_wu.is_cuda
            or old_wd.device != old_wu.device
            or tuple(old_wd.shape) != (pair.LOWRANK, pair.ROW_SIZE)
            or tuple(old_wu.shape) != (pair.ROW_SIZE, pair.LOWRANK)
            or inject.dtype != torch.float16
            or inject.device != old_wd.device
            or tuple(inject.shape) != (pair.HC_COUNT, pair.ROW_SIZE)
        ):
            return
        from sglang.srt.distributed import get_tp_group
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if (
            parallel.tp_size != 4
            or parallel.attn_tp_size != 4
            or parallel.pp_size != 1
            or is_dp_attention_enabled()
            or not get_moe_a2a_backend().is_none()
        ):
            raise ValueError(
                "SGLANG_SM70_PAIR_SHARDED_HC requires TP4 with pp_size=1, "
                "no DP attention and no MoE A2A"
            )
        group = get_tp_group()
        if group.world_size != 4:
            raise ValueError("SGLANG_SM70_PAIR_SHARDED_HC requires TP4")
        order = tuple(int(rank) for rank in envs.SGLANG_RING4_ORDER.get())
        if len(order) != 4 or sorted(order) != [0, 1, 2, 3]:
            raise ValueError(
                f"SGLANG_RING4_ORDER must be a permutation of 0..3, got {order}"
            )
        try:
            (
                half_down,
                half_up,
                peer_down,
                peer_up,
                side,
                pair_idx,
            ) = pair.shard_weights(
                old_wd.data,
                old_wu.data,
                group,
                group.rank_in_group,
                order,
            )
        except Exception as exc:
            raise RuntimeError(
                f"SGLANG_SM70_PAIR_SHARDED_HC neighbor IPC setup failed: {exc}"
            ) from exc
        pair.preinit_scratch(old_wd.device)
        w_down.weight = nn.Parameter(half_down, requires_grad=False)
        w_up.weight = nn.Parameter(half_up, requires_grad=False)
        old_wd.data = torch.empty(0, device="cpu")
        old_wu.data = torch.empty(0, device="cpu")
        self._sm70_pair_peer_down_ptr = peer_down
        self._sm70_pair_peer_up_ptr = peer_up
        self._sm70_pair_side = side
        self._sm70_pair_idx = pair_idx
        self._sm70_pair_sharded = True

    def _sm70_w8a16_post_load(self) -> None:
        if self._sm70_pair_sharded:
            return
        from sglang.kernels.ops.gemm import sm70_w8a16_dense

        if not sm70_w8a16_dense.w8a16_dense_enabled():
            return
        w_down = getattr(self, "input_mix_weight_down", None)
        w_up = getattr(self, "input_mix_weight_up", None)
        if w_down is None or w_up is None:
            return
        old_wd, old_wu = w_down.weight, w_up.weight
        if (
            old_wd.dtype != torch.float16
            or old_wu.dtype != torch.float16
            or not old_wd.is_cuda
            or not old_wu.is_cuda
            or old_wd.device != old_wu.device
            or old_wd.shape[1] % 64 != 0
            or old_wu.shape[1] % 64 != 0
            or old_wd.shape[1] != old_wu.shape[0]
            or old_wu.shape[0] != self.hc_count * self.hidden_size
        ):
            return
        if not sm70_w8a16_dense.preinit_w8a16_runtime(old_wd.device):
            return
        wd_u8, sd = sm70_w8a16_dense.quantize_w8a16_weight(old_wd.data)
        wu_u8, su = sm70_w8a16_dense.quantize_w8a16_weight(old_wu.data)
        w_down.weight = nn.Parameter(wd_u8, requires_grad=False)
        w_up.weight = nn.Parameter(wu_u8, requires_grad=False)
        self.register_buffer("input_mix_weight_down_scale", sd)
        self.register_buffer("input_mix_weight_up_scale", su)
        old_wd.data = torch.empty(0, device="cpu")
        old_wu.data = torch.empty(0, device="cpu")

    def _sm70_mix_supported(self, hyper_input_normed: torch.Tensor) -> bool:
        if torch.compiler.is_compiling():
            return False
        from sglang.kernels.ops.gemm import sm70_hc_mix

        return sm70_hc_mix.mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        )

    def _sm70_sharded_hc_runtime(self, hyper_input_normed: torch.Tensor):
        if not envs.SGLANG_SM70_SHARDED_HC.get() or not self._sm70_has_inject:
            return None
        from sglang.kernels.ops.gemm import sm70_hc_sharded

        if not sm70_hc_sharded.mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            self.block_inject_weight.weight,
        ):
            return None
        from sglang.srt.distributed import get_tp_group
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if (
            parallel.tp_size != 4
            or parallel.attn_tp_size != 4
            or is_dp_attention_enabled()
            or not get_moe_a2a_backend().is_none()
        ):
            return None
        group = get_tp_group()
        if group.world_size != 4:
            return None
        return group

    def _sm70_mix_forward(
        self, hyper_input_normed: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The mixed input, and the inject-gate partials when combine() can
        take them (two rows or more)."""
        from sglang.kernels.ops.gemm import sm70_hc_mix

        if sm70_hc_mix.use_gemm(hyper_input_normed.shape[0]):
            # combine() computes its own gates for these batches.
            mixed_input = sm70_hc_mix.hc_mix_gemm(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
            return mixed_input, None
        partials = None
        if self._sm70_inject_gate and sm70_hc_mix.gate_supported(
            hyper_input_normed, self.block_inject_weight.weight
        ):
            activated, partials = sm70_hc_mix.hc_down_with_gate(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.block_inject_weight.weight,
            )
        else:
            activated = sm70_hc_mix.hc_down(
                hyper_input_normed, self.input_mix_weight_down.weight
            )
        mixed_input = sm70_hc_mix.hc_up(
            activated, hyper_input_normed, self.input_mix_weight_up.weight
        )
        return mixed_input, partials

    def _flydsl_mix_ok(self) -> bool:
        if self._mix_flydsl_ok is None:
            self._mix_flydsl_ok = flydsl_hc_mix_weights_supported(
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
            )
        return self._mix_flydsl_ok

    def mix(
        self,
        hyper_input: torch.Tensor,
        normalized_input: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input, None)

        if normalized_input is not None:
            assert self.config.hc_per_branch_norm
            assert normalized_input.shape == hyper_input.shape
            hyper_input_normed = normalized_input
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        partials = None
        w8a16_mix = self.input_mix_weight_down.weight.dtype == torch.uint8
        sm70_mix_ok = (
            not w8a16_mix
            and self._sm70_mix
            and self._sm70_mix_supported(hyper_input_normed)
        )
        sharded_group = (
            self._sm70_sharded_hc_runtime(hyper_input_normed)
            if sm70_mix_ok
            else None
        )
        if self._sm70_pair_sharded:
            from sglang.kernels.ops.gemm import sm70_hc_pair_sharded
            from sglang.srt.distributed import get_tp_group

            mixed_input, partials = sm70_hc_pair_sharded.pair_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.block_inject_weight.weight,
                self._sm70_pair_peer_down_ptr,
                self._sm70_pair_peer_up_ptr,
                self._sm70_pair_side,
                self._sm70_pair_idx,
                get_tp_group(),
            )
            if hyper_input_normed.shape[0] < 2:
                partials = None
        elif w8a16_mix:
            from sglang.kernels.ops.gemm.sm70_w8a16_dense import w8a16_hc_mix

            mixed_input = w8a16_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_down_scale,
                self.input_mix_weight_up.weight,
                self.input_mix_weight_up_scale,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif sharded_group is not None:
            from sglang.kernels.ops.gemm import sm70_hc_sharded

            mixed_input, partials = sm70_hc_sharded.sharded_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.block_inject_weight.weight,
                sharded_group.rank_in_group,
                sharded_group.all_reduce,
            )
            if hyper_input_normed.shape[0] < 2:
                partials = None
        elif sm70_mix_ok:
            mixed_input, partials = self._sm70_mix_forward(hyper_input_normed)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.gemm.hc_mix_splitk import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif flydsl_hc_mix_supported(hyper_input_normed, self._flydsl_mix_ok()):
            from aiter.ops.flydsl.hc_mix import hc_mix, pack_hc_weights

            down = self.input_mix_weight_down.weight
            up = self.input_mix_weight_up.weight
            key = weight_cache_key(down, up)
            if self._mix_flydsl_weight_key != key:
                self._mix_flydsl_weights = pack_hc_weights(down, up, self.hc_count)
                self._mix_flydsl_weight_key = key
            mixed_input = hc_mix(hyper_input_normed, *self._mix_flydsl_weights).to(
                self.params_dtype
            )
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        stream = self._gate_stream
        if (
            stream is not None
            and hyper_input.shape[0] == 1
            and hyper_input.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import hc_combine_gate

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                partials = hc_combine_gate(
                    hyper_input_normed, self.block_inject_weight.weight
                )
            hyper_input_normed.record_stream(stream)
        return mixed_input, (hyper_input, hyper_input_normed, partials)

    def combine_and_normalize(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        next_norm: Optional[GroupedGemmaRMSNorm],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return the residual and its next HC normalization explicitly.

        The BF16 combine result is retained before calculating the next norm.
        Callers must only pass the norm when no PLE or other update intervenes.
        """
        hyper_input, _, partials = residuals
        if (
            partials is not None
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and next_norm.weight.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply_norm,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply_norm(
                block_output,
                hyper_input,
                partials,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
        if next_norm is not None:
            from sglang.kernels.ops.elementwise import sm70_hc_combine_norm

            fused_residuals = (
                residuals[:2]
                if len(residuals) == 3 and residuals[2] is None
                else residuals
            )
            if sm70_hc_combine_norm.supported(
                self, block_output, fused_residuals, next_norm
            ):
                return sm70_hc_combine_norm.combine_norm(
                    self, block_output, fused_residuals, next_norm
                )
        return self.combine(block_output, residuals), None

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        hyper_input, hyper_input_normed, partials = residuals
        if partials is not None and self._gate_stream is None:
            # Only the SM70 mix produces partials without a gate stream.
            from sglang.kernels.ops.gemm.sm70_hc_mix import hc_apply_gate

            return hc_apply_gate(block_output.contiguous(), hyper_input, partials)
        if partials is not None:
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply(block_output, hyper_input, partials)
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
