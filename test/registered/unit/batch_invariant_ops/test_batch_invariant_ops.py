# Adapted from https://github.com/thinking-machines-lab/batch_invariant_ops/blob/main/test_batch_invariance.py
import math
import unittest

import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops
from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# Note: MI300 (gfx942) has 64KB shared memory limit but kernel needs 66KB
# MI35x (gfx950/CDNA4) may have different limits - testing on MI35x only
register_cuda_ci(est_time=20, stage="nightly", runner_config="1-gpu-large")
# FlashInfer's batch-invariant kernels run on SM100-family parts only.
register_cuda_ci(est_time=90, stage="nightly", runner_config="4-gpu-b200")
register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

device_type = getattr(torch.accelerator.current_accelerator(), "type", "cpu")
torch.set_default_device(device_type)

# Just to get the logging out of the way
with set_batch_invariant_mode(True):
    pass


class TestBatchInvariantOps(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        batch_invariant_ops._ENABLE_MM_COMPARISON_TEST = True

    @classmethod
    def tearDownClass(cls):
        batch_invariant_ops._ENABLE_MM_COMPARISON_TEST = False

    def _test_batch_invariance(self, M, K, N, dtype):
        """
        Test that matrix operations produce identical results for:
        - Method 1: Matrix-vector multiplication (batch size 1)
        - Method 2: Matrix-matrix multiplication, then slice (full batch)
        """
        a = torch.linspace(-100, 100, M * K, dtype=dtype).reshape(M, K)

        # Create non-contiguous tensor
        b = torch.linspace(-100, 100, K * N, dtype=dtype).reshape(N, K)
        b = b.transpose(0, 1)

        # Method 1: Matrix-vector multiplication (batch size 1)
        out1 = torch.mm(a[:1], b)

        # Method 2: Matrix-matrix multiplication, then slice (full batch)
        out2_pre = torch.mm(a, b)
        out2 = out2_pre[:1]

        # Check if results are identical
        diff = (out1 - out2).abs().max()
        return diff.item()

    def _run_multiple_iterations(self, iters, M, K, N, dtype):
        """Run multiple iterations and collect diff statistics"""
        difflist = []
        for _ in range(iters):
            diff = self._test_batch_invariance(M, K, N, dtype)
            difflist.append(diff)
        return difflist

    def _assert_batch_invariant_results(self, difflist, dtype, test_name):
        """
        Assert that in batch-invariant mode:
        1. All diffs must not be NaN
        2. All diffs must be exactly 0
        3. Max, min, and diff of diffs must all be 0
        """
        max_diff = max(difflist)
        min_diff = min(difflist)
        diff_range = max_diff - min_diff

        # Check for NaN values
        self.assertFalse(
            math.isnan(max_diff), f"{test_name}: max_diff is NaN for {dtype}"
        )
        self.assertFalse(
            math.isnan(min_diff), f"{test_name}: min_diff is NaN for {dtype}"
        )
        self.assertFalse(
            math.isnan(diff_range), f"{test_name}: diff_range is NaN for {dtype}"
        )

        # Check that all diffs are exactly 0
        self.assertEqual(
            max_diff,
            0.0,
            f"{test_name}: max_diff must be 0 in batch-invariant mode, got {max_diff} for {dtype}",
        )
        self.assertEqual(
            min_diff,
            0.0,
            f"{test_name}: min_diff must be 0 in batch-invariant mode, got {min_diff} for {dtype}",
        )
        self.assertEqual(
            diff_range,
            0.0,
            f"{test_name}: diff_range must be 0 in batch-invariant mode, got {diff_range} for {dtype}",
        )

    def test_deepgemm_random_bf16_batch_invariance(self):
        if not batch_invariant_ops.ENABLE_JIT_DEEPGEMM:
            self.skipTest("DeepGEMM is unavailable on this device")

        deep_gemm = batch_invariant_ops.deep_gemm
        get_deterministic = getattr(deep_gemm, "get_deterministic_algorithms", None)
        original_mode = get_deterministic() if get_deterministic else None
        modes = (False, True) if get_deterministic else (None,)
        generator = torch.Generator(device=device_type).manual_seed(42)
        a = torch.randn(257, 4096, dtype=torch.bfloat16, generator=generator)
        b = torch.randn(4096, 4096, dtype=torch.bfloat16, generator=generator).T
        try:
            for mode in modes:
                if mode is not None:
                    deep_gemm.use_deterministic_algorithms(mode)
                with self.subTest(deterministic=mode):
                    ref = batch_invariant_ops._matmul_persistent_deepgemm(
                        a[:1], b, out_dtype=torch.bfloat16
                    )
                    for batch_size in (16, 64, 257):
                        out = batch_invariant_ops._matmul_persistent_deepgemm(
                            a[:batch_size], b, out_dtype=torch.bfloat16
                        )
                        torch.testing.assert_close(out[:1], ref, rtol=0, atol=0)
                    if get_deterministic:
                        self.assertEqual(get_deterministic(), mode)
        finally:
            if original_mode is not None:
                deep_gemm.use_deterministic_algorithms(original_mode)

    def _flashinfer_bi_softmax_device(self):
        from sglang.srt.layers.sampling_softmax import use_flashinfer_bi_softmax

        device = torch.device(device_type, torch.accelerator.current_device_index())
        if not use_flashinfer_bi_softmax(device):
            self.skipTest("FlashInfer's batch-invariant softmax is unavailable")
        return device

    def _deterministic_sampler(self):
        from types import SimpleNamespace

        from sglang.srt.layers.sampler import Sampler
        from sglang.srt.runtime_context import get_context, get_parallel

        self.enterContext(
            get_context().override_server_args(enable_deterministic_inference=True)
        )
        self.enterContext(
            get_parallel().override(tp_group=SimpleNamespace(device_group=None))
        )
        return Sampler()

    def test_deterministic_sampler_probs_batch_invariance(self):
        """Under --enable-deterministic-inference, the probabilities and the token
        the sampler draws for a request must not depend on the other rows of its
        batch, also when the vocabulary size is not a multiple of 4."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )

        self._flashinfer_bi_softmax_device()
        sampler = self._deterministic_sampler()
        batch_size, vocab_size = 65, 49155
        generator = torch.Generator(device=device_type).manual_seed(0)
        logits = 4 * torch.randn(batch_size, vocab_size, generator=generator)

        def sample(rows):
            num_rows = rows.stop - rows.start
            output = LogitsProcessorOutput(next_token_logits=logits[rows].clone())
            sampling_info = SamplingBatchInfo(
                vocab_size=vocab_size,
                device=device_type,
                temperatures=torch.full((num_rows, 1), 0.7),
                sampling_seed=torch.arange(rows.start, rows.stop),
                facts=SamplingFacts(seeded=True),
            )
            token_ids = sampler.forward(
                logits_output=output,
                sampling_info=sampling_info,
                return_logprob=False,
                top_logprobs_nums=[0] * num_rows,
                token_ids_logprobs=[None] * num_rows,
                positions=torch.zeros(num_rows, dtype=torch.int64),
            )
            # The standard path leaves the probabilities in the logits tensor.
            return output.next_token_logits, token_ids

        probs, token_ids = sample(slice(0, batch_size))
        for row in range(batch_size):
            lone_probs, lone_token_ids = sample(slice(row, row + 1))
            torch.testing.assert_close(lone_probs[0], probs[row], rtol=0, atol=0)
            self.assertEqual(lone_token_ids.item(), token_ids[row].item())

    def test_deterministic_softmax_routes(self):
        """`deterministic_softmax_` gives the bits of FlashInfer's batch-invariant
        softmax in place, also for the tensors FlashInfer does not write in place
        (a column-sliced view, a row block that is not 16-byte aligned), and
        torch.softmax's bits under the opt-out."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.sampling_softmax import deterministic_softmax_

        self._flashinfer_bi_softmax_device()
        from flashinfer.sampling import softmax

        batch_size, vocab_size = 65, 49155
        generator = torch.Generator(device=device_type).manual_seed(0)
        logits = 4 * torch.randn(batch_size, vocab_size + 5, generator=generator)

        with self.subTest(case="contiguous"):
            probs = logits[:, :vocab_size].contiguous()
            expected = softmax(probs, batch_invariant=True)
            deterministic_softmax_(probs)
            torch.testing.assert_close(probs, expected, rtol=0, atol=0)
        with self.subTest(case="column-sliced view"):
            wide = logits.clone()
            deterministic_softmax_(wide[:, :vocab_size])
            torch.testing.assert_close(wide[:, :vocab_size], expected, rtol=0, atol=0)
            torch.testing.assert_close(
                wide[:, vocab_size:], logits[:, vocab_size:], rtol=0, atol=0
            )
        with self.subTest(case="unaligned row block"):
            probs = logits[:, :vocab_size].contiguous()[1:]
            self.assertNotEqual(probs.data_ptr() % 16, 0)
            deterministic_softmax_(probs)
            torch.testing.assert_close(probs, expected[1:], rtol=0, atol=0)
        with self.subTest(case="opt-out"):
            probs = logits[:, :vocab_size].contiguous()
            torch_probs = torch.softmax(probs, dim=-1)
            with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(False):
                deterministic_softmax_(probs)
            torch.testing.assert_close(probs, torch_probs, rtol=0, atol=0)

    def test_deterministic_softmax_warmup_covers_runtime(self):
        """After the sampler's warm-up, no batch size compiles a softmax kernel
        at serving time."""
        from sglang.srt.layers.sampling_softmax import deterministic_softmax_

        device = self._flashinfer_bi_softmax_device()
        from flashinfer.batch_invariant.sampling.kernel import _compile_bucket

        vocab_size = 32003
        self._deterministic_sampler().warmup(vocab_size=vocab_size, device=str(device))
        misses = _compile_bucket.cache_info().misses
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        for batch_size in (*range(1, sm_count + 2), 1024):
            deterministic_softmax_(torch.zeros(batch_size, vocab_size))
        self.assertEqual(_compile_bucket.cache_info().misses, misses)

    def test_small_matrices(self):
        """Test batch invariance with small matrix sizes"""
        test_cases = [
            ("Small-1", 8, 64, 128),
            ("Small-2", 16, 128, 256),
            ("Small-3", 4, 32, 64),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_medium_matrices(self):
        """Test batch invariance with medium matrix sizes"""
        test_cases = [
            ("Medium-1", 32, 128, 1024),
            ("Medium-2", 64, 512, 2048),
            ("Medium-3", 24, 192, 768),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_large_matrices(self):
        """Test batch invariance with large matrix sizes"""
        test_cases = [
            ("Large-1", 128, 1024, 4096),
            ("Large-2", 256, 2048, 8192),
            ("Large-3", 96, 768, 3072),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def _test_bmm_batch_invariance(self, B, M, K, N, dtype):
        """
        Test that BMM operations produce identical results for:
        - Method 1: BMM with subset of batches
        - Method 2: BMM with all batches, then slice
        """
        a = torch.linspace(-100, 100, B * M * K, dtype=dtype).reshape(B, M, K)
        b = torch.linspace(-100, 100, B * K * N, dtype=dtype).reshape(B, K, N)

        # Method 1: BMM with subset (first 2 batches)
        subset_size = min(2, B)
        out1 = torch.bmm(a[:subset_size], b[:subset_size])

        # Method 2: BMM with all batches, then slice
        out2_pre = torch.bmm(a, b)
        out2 = out2_pre[:subset_size]

        # Check if results are identical
        diff = (out1 - out2).abs().max()
        return diff.item()

    def _run_bmm_multiple_iterations(self, iters, B, M, K, N, dtype):
        """Run multiple BMM iterations and collect diff statistics"""
        difflist = []
        for _ in range(iters):
            diff = self._test_bmm_batch_invariance(B, M, K, N, dtype)
            difflist.append(diff)
        return difflist

    def test_bmm_small_matrices(self):
        """Test BMM batch invariance with small matrix sizes"""
        test_cases = [
            ("BMM-Small-1", 4, 8, 64, 128),
            ("BMM-Small-2", 8, 16, 128, 256),
            ("BMM-Small-3", 6, 4, 32, 64),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_bmm_medium_matrices(self):
        """Test BMM batch invariance with medium matrix sizes"""
        test_cases = [
            ("BMM-Medium-1", 8, 32, 128, 1024),
            ("BMM-Medium-2", 16, 64, 512, 2048),
            ("BMM-Medium-3", 12, 24, 192, 768),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_bmm_large_matrices(self):
        """Test BMM batch invariance with large matrix sizes"""
        test_cases = [
            ("BMM-Large-1", 16, 128, 1024, 4096),
            ("BMM-Large-2", 32, 256, 2048, 8192),
            ("BMM-Large-3", 24, 96, 768, 3072),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)


if __name__ == "__main__":
    unittest.main()
