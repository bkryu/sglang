"""FlashInfer's batch-invariant softmax, log-softmax and token log-probabilities
for the deterministic mode.

Opt-in (SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_SAMPLING=1): the mode's
log-softmax bits are those of the Triton kernel behind `aten::_log_softmax`,
shared with the trainers that install these overrides, and FlashInfer reduces a
row in another fixed order. With the switch on the three entries share one row
normaliser: a token's log-probability is the log-softmax row at its id, bit for
bit, whether a row was formed or not. A trainer matches by setting the same
switch in its process, or by calling
flashinfer.sampling.log_softmax(..., batch_invariant=True).
"""

from __future__ import annotations

import functools

import torch
from packaging.version import Version

from sglang._lazy_import import LazyImport
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_flashinfer_available

# Resolved on first call: builds without FlashInfer must still import this module.
_log_softmax = LazyImport("flashinfer.sampling", "log_softmax")
_log_probs = LazyImport("flashinfer.sampling", "log_probs")
_softmax = LazyImport("flashinfer.sampling", "softmax")

# The logits dtypes FlashInfer's row kernels take.
ROW_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@functools.cache
def _flashinfer_bi_sampling_available(device: torch.device) -> bool:
    if device.type != "cuda" or not is_flashinfer_available():
        return False
    import flashinfer

    # The entries' batch_invariant flag (and the 16-bit log-softmax output)
    # need FlashInfer 0.7.6; drop this check once the pin is >= 0.7.6.
    if Version(flashinfer.__version__) < Version("0.7.6"):
        return False
    from flashinfer.batch_invariant import is_supported_device
    from flashinfer.batch_invariant.sampling.api import LSE_ROW_ARCHS

    return is_supported_device(device, LSE_ROW_ARCHS)


def use_flashinfer_bi_sampling(device: torch.device) -> bool:
    """The opt-in switch; set where the kernels are unavailable it raises
    instead of keeping the mode's own kernels, so a run's bits are never ambiguous."""
    if not envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_SAMPLING.get():
        return False
    if not _flashinfer_bi_sampling_available(device):
        raise RuntimeError(
            "SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_SAMPLING=1 needs "
            "FlashInfer's batch-invariant sampling kernels: FlashInfer >= 0.7.6 "
            f"and a CUDA device they support (got {device}). Unset it to keep "
            "the deterministic mode's own kernels."
        )
    return True


def log_softmax(input: torch.Tensor, *, half_to_float: bool) -> torch.Tensor:
    """`aten::_log_softmax` over the last dimension: the float32 row for
    ``half_to_float``, else the input dtype (a 16-bit row is the float32 row
    rounded once)."""
    return _log_softmax(
        input.contiguous(),
        batch_invariant=True,
        out_dtype=torch.float32 if half_to_float else input.dtype,
    )


def softmax_(logits: torch.Tensor) -> None:
    """Softmax over the last dimension, in place."""
    if logits.is_contiguous() and logits.data_ptr() % 16 == 0:
        _softmax(logits, batch_invariant=True, out=logits)
    else:
        # FlashInfer writes ``out=`` only into a contiguous, 16-byte aligned
        # buffer, and refuses any other one rather than copying.
        logits.copy_(_softmax(logits, batch_invariant=True))


def token_logprobs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """The float32 log-probability of one token id per row: the value of
    `log_softmax(logits)` at that id, without the row."""
    return _log_probs(logits, token_ids, batch_invariant=True)


def warmup(*, vocab_size: int, device: torch.device, half_dtype_rows: bool) -> None:
    """Compile the kernels the three entries launch for ``vocab_size``, so that
    no request waits for a compilation. ``half_dtype_rows`` adds the bf16
    log-softmax row of the RL on-policy path."""
    if not use_flashinfer_bi_sampling(device):
        return
    # FlashInfer compiles a kernel per launch configuration at first use, and
    # picks the configuration from the row count up to the SM count.
    rows = torch.cuda.get_device_properties(device).multi_processor_count + 1
    logits = torch.zeros((rows, vocab_size), dtype=torch.float32, device=device)
    token_ids = torch.zeros(rows, dtype=torch.int64, device=device)
    half_logits = logits.bfloat16() if half_dtype_rows else None
    for n in range(1, rows + 1):
        log_softmax(logits[:n], half_to_float=False)
        token_logprobs(logits[:n], token_ids[:n])
        if half_logits is not None:
            log_softmax(half_logits[:n], half_to_float=False)
        softmax_(logits[:n])
