"""The deterministic mode's batch-invariant draw.

Under --enable-deterministic-inference a request's sampled token must not
depend on the other requests in its batch. The torch chain (softmax, sort,
cumsum cut-off, hashed Gumbel draw) does not guarantee that: which of its two
routines draws is decided per batch, and its reductions round differently with
the batch shape. FlashInfer's batch-invariant samplers draw a row's token from
its logits, its top-k / top-p and its (seed, position) key alone. They run on
the devices FlashInfer covers
(SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS=0 opts out); the rows they
do not cover (min-p, sampling-mask capture) and other devices keep the torch
chain.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
from packaging.version import Version

from sglang._lazy_import import LazyImport
from sglang.kernels.ops.sampling import argmax as sampler_argmax
from sglang.srt.environ import envs
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.utils.device import is_flashinfer_available

# Resolved on first call: builds without FlashInfer must still import this module.
_sampling_from_logits = LazyImport("flashinfer.sampling", "sampling_from_logits")
_top_k_top_p_sampling_from_logits = LazyImport(
    "flashinfer.sampling", "top_k_top_p_sampling_from_logits"
)


@functools.cache
def _flashinfer_bi_sampler_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not is_flashinfer_available():
        return False
    import flashinfer

    # The samplers' batch_invariant flag needs FlashInfer 0.7.6; drop this
    # check once the pin is >= 0.7.6.
    if Version(flashinfer.__version__) < Version("0.7.6"):
        return False
    from flashinfer.batch_invariant import is_supported_device
    from flashinfer.batch_invariant.sampling.draw_api import DRAW_ARCHS
    from flashinfer.batch_invariant.sampling.draw_support_api import SUPPORT_ARCHS

    return is_supported_device(device, DRAW_ARCHS) and is_supported_device(
        device, SUPPORT_ARCHS
    )


def use_flashinfer_bi_sampler(device: torch.device) -> bool:
    """Whether FlashInfer's batch-invariant samplers draw on ``device`` under
    the deterministic mode."""
    return (
        envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.get()
        and _flashinfer_bi_sampler_supported(device)
    )


def covers_some_row(sampling_info: SamplingBatchInfo) -> bool:
    """False when the torch chain serves the whole batch: its rows carry no
    seed, or every row returns a sampling mask."""
    if sampling_info.sampling_seed is None:
        return False
    mask_rows = sampling_info.sampling_mask_batch_indices
    return mask_rows is None or mask_rows.numel() < sampling_info.top_ks.numel()


def torch_chain_rows(sampling_info: SamplingBatchInfo) -> Optional[torch.Tensor]:
    """The rows FlashInfer's batch-invariant samplers do not cover, as a bool
    mask on the device: min-p rows and rows that return a sampling mask. None
    when they cover every row."""
    rows = None
    if sampling_info.facts.need_min_p:
        rows = sampling_info.min_ps > 0
    mask_rows = sampling_info.sampling_mask_batch_indices
    if mask_rows is not None:
        if rows is None:
            rows = torch.zeros_like(sampling_info.top_ks, dtype=torch.bool)
        rows = rows.index_fill(0, mask_rows, True)
    return rows


def sample_from_logits(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    positions: torch.Tensor,
) -> torch.Tensor:
    """One int32 token per row of temperature-scaled ``logits``.

    A row's token depends on its logits, its top-k and top-p, its seed and its
    position alone. An input FlashInfer's kernels do not accept raises
    FlashInfer's ``BatchInvariantUnsupportedError``.
    """
    facts = sampling_info.facts
    keys = {
        "seed": sampling_info.sampling_seed,
        "offset": positions.to(torch.int64),
        "batch_invariant": True,
    }
    if facts.need_top_k or facts.need_top_p:
        token_ids = _top_k_top_p_sampling_from_logits(
            logits,
            sampling_info.top_ks,
            sampling_info.top_ps,
            filter_apply_order="joint",
            **keys,
        )
    else:
        token_ids = _sampling_from_logits(logits, **keys)
    # FlashInfer returns -1 for a row without a positive finite weight (all
    # -inf, a NaN); the torch chain returns an arbitrary valid id there.
    token_ids.clamp_(min=0)
    if facts.any_greedy:
        # top_k == 1 keeps every token tied at the maximum and draws among
        # them; a greedy row takes the argmax, as an all-greedy batch does.
        token_ids = torch.where(
            sampling_info.top_ks == 1,
            sampler_argmax(logits).to(torch.int32),
            token_ids,
        )
    return token_ids


def warmup_flashinfer_bi_sampler(*, vocab_size: int, device: torch.device) -> None:
    """Compile the kernels `sample_from_logits` launches for ``vocab_size``, so
    that no request waits for a compilation."""
    if not use_flashinfer_bi_sampler(device):
        return
    # FlashInfer compiles a kernel per launch configuration at first use, and
    # picks the configuration from the row count up to the SM count.
    rows = torch.cuda.get_device_properties(device).multi_processor_count + 1
    logits = torch.zeros((rows, vocab_size), dtype=torch.float32, device=device)
    keys = torch.zeros(rows, dtype=torch.int64, device=device)
    top_ks = torch.full((rows,), TOP_K_ALL, dtype=torch.int32, device=device)
    top_ps = torch.ones(rows, dtype=torch.float32, device=device)
    for n in range(1, rows + 1):
        _sampling_from_logits(
            logits[:n], seed=keys[:n], offset=keys[:n], batch_invariant=True
        )
        _top_k_top_p_sampling_from_logits(
            logits[:n],
            top_ks[:n],
            top_ps[:n],
            filter_apply_order="joint",
            seed=keys[:n],
            offset=keys[:n],
            batch_invariant=True,
        )
