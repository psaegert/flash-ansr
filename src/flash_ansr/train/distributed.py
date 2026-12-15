"""Data-parallel training on the GPUs of one node: the process group, reductions and a sharded Newton-Schulz step.

One process per GPU, launched by ``torchrun``. Every rank holds the whole model and the whole optimizer state, so a
checkpoint has the single-process format and resumes at any number of ranks. The global batch is split over the
ranks; DistributedDataParallel averages the gradients, and the trainer normalizes each loss by its global count
(supervised tokens, valid points), so N ranks at ``B / N`` examples each take the step one process takes at ``B``,
up to the order of summation.

At one process (no ``WORLD_SIZE`` in the environment, or ``WORLD_SIZE=1``) nothing here communicates and the
trainer runs its single-process code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistContext:
    """Where this process sits in the job. ``world_size == 1`` is the single-process run."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def enabled(self) -> bool:
        """``True`` when there is more than one rank."""
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        """``True`` on rank 0, the rank that logs and writes checkpoints."""
        return self.rank == 0

    @classmethod
    def from_env(cls) -> "DistContext":
        """The context ``torchrun`` describes in the environment, without joining the process group."""
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size <= 1:
            return SINGLE
        rank = int(os.environ["RANK"])
        return cls(rank=rank, world_size=world_size, local_rank=int(os.environ.get("LOCAL_RANK", rank)))


SINGLE = DistContext()


def init_from_env(device: str) -> DistContext:
    """Join the process group ``torchrun`` describes in the environment, or return :data:`SINGLE`.

    NCCL on CUDA devices, gloo on the CPU. On CUDA each rank uses the GPU numbered by ``LOCAL_RANK``.
    """
    ctx = DistContext.from_env()
    if not ctx.enabled:
        return ctx
    on_cuda = torch.device(device).type == "cuda"
    if on_cuda:
        torch.cuda.set_device(ctx.local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl" if on_cuda else "gloo")
    return ctx


def all_reduce_sum_(tensor: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    """Sum ``tensor`` over the ranks in place (nothing at one process) and return it."""
    if ctx.enabled:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def all_gather_objects(value: Any, ctx: DistContext) -> list[Any]:
    """Every rank's ``value``, in rank order (``[value]`` at one process). For small, infrequent payloads."""
    if not ctx.enabled:
        return [value]
    gathered: list[Any] = [None] * ctx.world_size
    dist.all_gather_object(gathered, value)
    return gathered


def barrier(ctx: DistContext) -> None:
    """Wait for every rank (nothing at one process)."""
    if ctx.enabled:
        dist.barrier()


def sharded_stack_map(stacked: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor],
                      ctx: DistContext) -> torch.Tensor:
    """``fn(stacked)`` for a stack of independent matrices ``[B, m, n]``, with the stack split over the ranks.

    Each rank applies ``fn`` to its contiguous share of the stack and the shares are gathered back, so every rank
    ends with the whole result. ``fn`` must treat each matrix on its own (Newton-Schulz does). A stack shorter than
    the number of ranks is computed whole on every rank: padding it would cost more than it saves.
    """
    count = stacked.shape[0]
    if not ctx.enabled or count < ctx.world_size:
        return fn(stacked)
    per_rank = -(-count // ctx.world_size)
    padding = per_rank * ctx.world_size - count
    if padding:
        stacked = torch.cat([stacked, stacked.new_zeros((padding, *stacked.shape[1:]))])
    local = fn(stacked[ctx.rank * per_rank:(ctx.rank + 1) * per_rank]).contiguous()
    gathered = local.new_empty((per_rank * ctx.world_size, *local.shape[1:]))
    dist.all_gather(list(gathered.chunk(ctx.world_size)), local)
    return gathered[:count]
