"""Which softmax the deterministic sampler runs.

torch.softmax on CUDA sums a row in an order that depends on the alignment of
the row's first element, so when the vocabulary size is not a multiple of 4 a
row inside a batch can differ in the last bits from the same row computed
alone. FlashInfer's batch-invariant softmax gives a row the same bits wherever
it sits. Policy under --enable-deterministic-inference: FlashInfer's
batch-invariant kernel on the devices FlashInfer covers
(SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS=0 opts out), torch.softmax
elsewhere.
"""

from __future__ import annotations

import functools

import torch
from packaging.version import Version

from sglang._lazy_import import LazyImport
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_flashinfer_available

# Resolved on first call: builds without FlashInfer must still import this module.
_flashinfer_softmax = LazyImport("flashinfer.sampling", "softmax")


@functools.cache
def _flashinfer_bi_softmax_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not is_flashinfer_available():
        return False
    import flashinfer

    # softmax(batch_invariant=True, out=) needs FlashInfer 0.7.6; drop this
    # check once the pin is >= 0.7.6.
    if Version(flashinfer.__version__) < Version("0.7.6"):
        return False
    from flashinfer.batch_invariant import is_supported_device
    from flashinfer.batch_invariant.sampling.api import LSE_ROW_ARCHS

    return is_supported_device(device, LSE_ROW_ARCHS)


def use_flashinfer_bi_softmax(device: torch.device) -> bool:
    """Whether `deterministic_softmax_` runs FlashInfer's batch-invariant kernel
    on ``device``."""
    return (
        envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.get()
        and _flashinfer_bi_softmax_supported(device)
    )


def deterministic_softmax_(logits: torch.Tensor) -> None:
    """Softmax over the last dimension, in place, for the deterministic sampler.

    An input FlashInfer's batch-invariant kernel does not accept raises
    FlashInfer's ``BatchInvariantUnsupportedError``.
    """
    if not use_flashinfer_bi_softmax(logits.device):
        logits[:] = torch.softmax(logits, dim=-1)
    elif logits.is_contiguous() and logits.data_ptr() % 16 == 0:
        _flashinfer_softmax(logits, batch_invariant=True, out=logits)
    else:
        # FlashInfer writes ``out=`` only into a contiguous, 16-byte aligned
        # buffer, and refuses any other one rather than copying.
        logits.copy_(_flashinfer_softmax(logits, batch_invariant=True))


def warmup_deterministic_softmax(*, vocab_size: int, device: torch.device) -> None:
    """Compile the kernels `deterministic_softmax_` launches for ``vocab_size``,
    so that no request waits for a compilation."""
    if not use_flashinfer_bi_softmax(device):
        return
    # FlashInfer compiles a kernel per launch configuration at first use, and
    # picks the configuration from the row count while it is below the SM count.
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    logits = torch.zeros((sm_count, vocab_size), dtype=torch.float32, device=device)
    for rows in range(1, sm_count + 1):
        deterministic_softmax_(logits[:rows])
