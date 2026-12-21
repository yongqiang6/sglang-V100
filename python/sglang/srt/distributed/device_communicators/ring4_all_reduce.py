"""Opt-in, neighbor-only two-round all-reduce for four GPUs on an NVLink cycle.

Unlike custom-AR v2, this communicator never maps diagonal GPU memory. It owns
one cudaMalloc workspace, opens IPC mappings to exactly its two neighbors, and
uses system-scope stores/loads without remote atomic operations. All operations
sharing this communicator must be ordered on the GPU, also across graph replays.
"""

import logging
from contextlib import contextmanager
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.ops.communication.all_reduce import IPCManager
from sglang.kernels.ops.communication.ring4_all_reduce import (
    get_ring4_all_reduce_module,
    ring4_all_reduce,
)
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.distributed.device_communicators.ring4_utils import (
    RING4_CANDIDATES,
    ring4_partners,
    ring4_region_for_bytes,
    ring4_winner,
    ring4_workspace_regions,
)
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class Ring4AllReduce:
    """Custom-AR interface; unsupported tensors continue through the NCCL path."""

    needs_group_for_close = True

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_size: Optional[int] = None,
    ):
        self.disabled = True
        self.original_disabled = True
        self.hc_pair_workspace = None
        self._allocation = None
        self._ipc_manager = None
        self._lib = None
        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.world_size != 4:
            return
        assert dist.get_backend(group) != dist.Backend.NCCL
        self.num_blocks = envs.SGLANG_RING4_NUM_BLOCKS.get()
        self.use_register_cache = envs.SGLANG_RING4_USE_REGISTER_CACHE.get()
        self.autotune = envs.SGLANG_RING4_AUTOTUNE.get() and self.use_register_cache
        self.bidirectional = envs.SGLANG_RING4_BIDIRECTIONAL.get()
        self.tuned = {}
        self.optimize_sync = envs.SGLANG_RING4_OPT_SYNC.get()
        self.tagged_packets = envs.SGLANG_RING4_USE_TAGGED_PACKETS.get()
        self.fuse_hc = (
            envs.SGLANG_RING4_FUSE_HC_COMBINE.get()
            and not self.tagged_packets
            and not envs.SGLANG_SM70_HC_COMBINE_NORM.get()
        )
        self.full_down = envs.SGLANG_V100_MOE_DOWN_FUSE_SHARED_FULL.get()
        self.overlap_down = envs.SGLANG_V100_MOE_DOWN_RING4_OVERLAP.get()
        self.order = tuple(int(rank) for rank in envs.SGLANG_RING4_ORDER.get())
        self.first_peer, self.second_peer = ring4_partners(self.rank, self.order)
        self.max_size = envs.SGLANG_RING4_MAX_BYTES.get()
        if max_size is not None:
            self.max_size = min(self.max_size, max_size)
        self.workspace_regions = ring4_workspace_regions(
            self.max_size, self.num_blocks, self.tagged_packets, autotune=self.autotune
        )
        last_region = self.workspace_regions[-1]
        workspace_size = last_region.offset + last_region.size_bytes

        use_hc_pair = (
            envs.SGLANG_SM70_PAIR_SHARDED_HC.get()
            and envs.SGLANG_SM70_HC_PAIR_IPC.get()
        )

        # Agree before allocating or launching: different capacities/geometry or
        # rank order would otherwise make peers poll incompatible inboxes.
        config = (
            self.order,
            self.max_size,
            self.num_blocks,
            self.use_register_cache,
            self.optimize_sync,
            self.tagged_packets,
            self.workspace_regions,
            self.overlap_down,
            self.full_down,
            self.fuse_hc,
            self.autotune,
            self.bidirectional,
            use_hc_pair,
        )
        # Diverging between one full and two split calls would desynchronize
        # peer counters even when every message fits in the same workspace.
        if self.overlap_down or self.full_down:
            config += (
                envs.SGLANG_V100_NVFP4_MOE_DECODE.get(),
                envs.SGLANG_V100_NVFP4_MOE_DECODE_MAX_TOKENS.get(),
                envs.SGLANG_V100_NVFP4_MOE_HALF_PARTIALS.get(),
            )
        configs = [None] * self.world_size
        dist.all_gather_object(configs, config, group=group)
        if any(other != config for other in configs):
            raise ValueError(f"Ring4 configuration differs between ranks: {configs}")
        if not self._has_neighbor_links():
            logger.warning(
                "Ring4 disabled: expected four local CUDA SM70+ GPUs with "
                "NVLink/P2P on every edge of group-rank cycle %s; using NCCL",
                self.order,
            )
            return

        # Warm the module before model warmup/capture; no allocation/IPC or JIT
        # compilation is needed by capture() or by the first graph replay.
        error = None
        try:
            if use_hc_pair:
                from sglang.kernels.ops.communication.hc_pair import get_hc_pair_module

                # Separate double buffers and counters from both Ring4 geometries.
                hc_offset = (workspace_size + 127) & ~127
                workspace_size = hc_offset + get_hc_pair_module().workspace_size()
            variants = {
                (region.num_blocks, tiles)
                for region in self.workspace_regions
                if not self.autotune or region.num_blocks in (4, 16)
                for tiles in ((0, 1, 4) if self.use_register_cache else (0,))
            }
            if self.autotune:
                for size, choices in RING4_CANDIDATES.items():
                    if size <= self.max_size:
                        variants.update(choices)
            for blocks, tiles in sorted(variants):
                for fuse_hc in ((False, True) if self.fuse_hc else (False,)):
                    get_ring4_all_reduce_module(
                        blocks,
                        tiles,
                        self.optimize_sync,
                        self.tagged_packets,
                        self.bidirectional,
                        fuse_hc,
                    )
        except Exception as exc:
            error = repr(exc)
        errors = [None] * self.world_size
        dist.all_gather_object(errors, error, group=group)
        if any(item is not None for item in errors):
            raise RuntimeError(f"Ring4 JIT compilation failed: {errors}")
        self._init_workspace(workspace_size)
        if self.autotune:
            self._tune()
        if use_hc_pair:
            self.hc_pair_workspace = (
                self._allocation.value + hc_offset,
                self.first_peer_ptr + hc_offset,
            )
            logger.info("HC pair IPC enabled: rank=%d peer=%d", self.rank, self.first_peer)
        self.down_stream = (
            torch.cuda.Stream(device=self.device)
            if self.overlap_down or self.full_down
            else None
        )
        self.disabled = False
        self.original_disabled = False
        logger.info(
            "Ring4 enabled: rank=%d cycle=%s partners=(%d,%d) max_bytes=%d "
            "workspace=%d bytes blocks=%d register_cache=%s optimize_sync=%s "
            "tagged_packets=%s bidirectional=%s fuse_hc=%s regions=%s; "
            "FP16 input, FP32 pair sums, neighbor IPC only",
            self.rank,
            self.order,
            self.first_peer,
            self.second_peer,
            self.max_size,
            workspace_size,
            self.num_blocks,
            self.use_register_cache,
            self.optimize_sync,
            self.tagged_packets,
            self.bidirectional,
            self.fuse_hc,
            [
                (region.max_bytes, region.num_blocks)
                for region in self.workspace_regions
            ],
        )

    def _has_neighbor_links(self) -> bool:
        from sglang.srt.distributed.parallel_state import in_the_same_node_as

        from .custom_all_reduce_utils import (
            gather_physical_device_ids,
            is_full_nvlink,
        )

        if not all(in_the_same_node_as(self.group, source_rank=0)):
            return False
        physical_ids = gather_physical_device_ids(self.group, self.device)
        device_indices = [None] * self.world_size
        dist.all_gather_object(device_indices, self.device.index, group=self.group)
        try:
            valid = (
                torch.cuda.get_device_capability(self.device)[0] >= 7
                and len(set(physical_ids)) == 4
                and all(
                    is_full_nvlink([physical_ids[self.rank], physical_ids[peer]], 2)
                    and torch.cuda.can_device_access_peer(
                        self.device.index, device_indices[peer]
                    )
                    for peer in (self.first_peer, self.second_peer)
                )
            )
        except Exception:
            logger.exception("Ring4 neighbor capability check failed")
            valid = False
        statuses = [None] * self.world_size
        dist.all_gather_object(statuses, valid, group=self.group)
        return all(statuses)

    def _init_workspace(self, workspace_size: int) -> None:
        handle, error = None, None
        try:
            with torch.cuda.device(self.device):
                self._lib = CudaRTLibrary()
                self._allocation = self._lib.cudaMalloc(workspace_size)
                self._lib.cudaMemset(self._allocation, 0, workspace_size)
                torch.cuda.synchronize(self.device)
                self._ipc_manager = IPCManager()
                handles = self._ipc_manager.batch_get_handles([self._allocation.value])
                handle = [(list(item[0]), int(item[1])) for item in handles]
        except Exception as exc:
            error = repr(exc)
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, (handle, error), group=self.group)
        if any(item[1] is not None for item in gathered):
            self._release_local_resources()
            raise RuntimeError(f"Ring4 workspace allocation/export failed: {gathered}")

        error = None
        try:
            with torch.cuda.device(self.device):
                self.first_peer_ptr = int(
                    self._ipc_manager.batch_open_handles(gathered[self.first_peer][0])[
                        0
                    ]
                )
                self.second_peer_ptr = int(
                    self._ipc_manager.batch_open_handles(gathered[self.second_peer][0])[
                        0
                    ]
                )
        except Exception as exc:
            error = repr(exc)
        errors = [None] * self.world_size
        dist.all_gather_object(errors, error, group=self.group)
        if any(item is not None for item in errors):
            self._close_mappings()
            dist.barrier(group=self.group)
            self._release_local_resources()
            raise RuntimeError(f"Ring4 neighbor IPC open failed: {errors}")
        dist.barrier(group=self.group)

    def should_custom_ar(self, input: torch.Tensor) -> bool:
        nbytes = input.numel() * input.element_size()
        return (
            not self.disabled
            and input.device == self.device
            and input.dtype == torch.float16
            and input.is_contiguous()
            and 0 < nbytes <= self.max_size
            and nbytes % 16 == 0
            and input.data_ptr() % 16 == 0
        )

    @torch.inference_mode()
    def _tune(self):
        """Capture once per candidate, then choose the same winner on every rank."""
        regions = {r.num_blocks: r for r in self.workspace_regions}
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            for size, choices in RING4_CANDIDATES.items():
                if size > self.max_size:
                    continue
                x = torch.full(
                    (size // 2,), self.rank + 1, device=self.device, dtype=torch.float16
                )
                out = torch.empty_like(x)
                graphs = []
                for blocks, tiles in choices:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        for _ in range(16):
                            self._launch(x, out, regions[blocks], tiles)
                    graphs.append(graph)
                samples = [[] for _ in choices]
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                valid = True
                for iteration in range(6):
                    for offset in range(len(graphs)):
                        i = (offset + iteration) % len(graphs)
                        # Warm up and align peers before starting the timer.
                        graphs[i].replay()
                        start.record()
                        graphs[i].replay()
                        end.record()
                        end.synchronize()
                        if iteration:
                            samples[i].append(start.elapsed_time(end) * 1000 / 16)
                        else:
                            valid &= bool((out == 10).all().item())
                results = [None] * self.world_size
                dist.all_gather_object(results, (valid, samples), group=self.group)
                if not all(ok for ok, _ in results):
                    raise RuntimeError(
                        f"Ring4 autotune failed verification for {size} bytes"
                    )
                winner, scores = ring4_winner([times for _, times in results])
                blocks, tiles = choices[winner]
                self.tuned[size] = (regions[blocks], tiles)
                if self.rank == 0:
                    logger.info(
                        "Ring4 autotune bytes=%d blocks=%d tiles=%d median_us=%s",
                        size,
                        blocks,
                        tiles,
                        dict(zip(choices, scores)),
                    )

    def custom_all_reduce(
        self,
        input: torch.Tensor,
        *,
        output: Optional[torch.Tensor] = None,
        hc: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        size = input.numel() * input.element_size()
        choice = self.tuned.get(size)
        if choice is not None:
            return self._launch(input, output, *choice, hc=hc)
        region = ring4_region_for_bytes(self.workspace_regions, size)
        return self._launch(input, output, region, hc=hc)

    def _launch(self, input, output, region, tiles=None, *, hc=None):
        return ring4_all_reduce(
            input,
            self._allocation.value + region.offset,
            self.first_peer_ptr + region.offset,
            self.second_peer_ptr + region.offset,
            region.max_bytes,
            region.num_blocks,
            self.use_register_cache,
            self.optimize_sync,
            self.tagged_packets,
            output=output,
            register_tiles=tiles,
            bidirectional=self.bidirectional,
            hc=hc,
        )

    @contextmanager
    def capture(self):
        # Each geometry's workspace and counters persist across all graphs;
        # selection uses tensor shape only. No registration or phase reset.
        yield

    def _close_mappings(self) -> None:
        with torch.cuda.device(self.device):
            if self._ipc_manager is not None:
                self._ipc_manager.destroy()
                self._ipc_manager = None

    def _release_local_resources(self) -> None:
        self.hc_pair_workspace = None
        self._close_mappings()
        with torch.cuda.device(self.device):
            if self._allocation is not None:
                self._lib.cudaFree(self._allocation)
                self._allocation = None

    def close(self) -> None:
        """Collective shutdown, before destroying the group's CPU process group."""
        if self._allocation is None:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.disabled = True
        self.original_disabled = True
        self._close_mappings()
        # Exporters must keep allocations alive until every importer unmaps.
        dist.barrier(group=self.group)
        self._release_local_resources()

    def __del__(self):
        # No collectives from GC: init failures and interpreter shutdown may
        # reach this after another rank has exited or destroyed its groups.
        try:
            self._release_local_resources()
        except Exception:
            pass
