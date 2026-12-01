# Adapted from https://github.com/thinking-machines-lab/batch_invariant_ops/blob/main/test_batch_invariance.py
import math
import unittest
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops
from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# Note: MI300 (gfx942) has 64KB shared memory limit but kernel needs 66KB
# MI35x (gfx950/CDNA4) may have different limits - testing on MI35x only
register_cuda_ci(est_time=20, stage="nightly", runner_config="1-gpu-large")
# FlashInfer's batch-invariant kernels run on SM100-family parts only.
register_cuda_ci(est_time=120, stage="nightly", runner_config="4-gpu-b200")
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

    def _flashinfer_bi_sampler_device(self):
        from sglang.srt.layers.sampling_deterministic import use_flashinfer_bi_sampler

        device = torch.device(device_type, torch.accelerator.current_device_index())
        if not use_flashinfer_bi_sampler(device):
            self.skipTest("FlashInfer's batch-invariant samplers are unavailable")
        return device

    def _deterministic_sampler(self):
        from sglang.srt.layers.sampler import Sampler
        from sglang.srt.runtime_context import get_context, get_parallel

        self.enterContext(
            get_context().override_server_args(enable_deterministic_inference=True)
        )
        self.enterContext(
            get_parallel().override(tp_group=SimpleNamespace(device_group=None))
        )
        return Sampler()

    @staticmethod
    def _sample(sampler, logits, rows, *, top_ks, top_ps, min_ps=None, mask_rows=None):
        """Sample ``rows`` of a batch as one launch: row ``i`` is a request with
        seed ``i`` at position ``i`` and temperature 0.7 (1.0 when greedy)."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )

        rows = torch.as_tensor(rows)
        top_ks = torch.as_tensor(top_ks, dtype=torch.int32)[rows]
        top_ps = torch.as_tensor(top_ps, dtype=torch.float32)[rows]
        min_ps = torch.zeros_like(top_ps) if min_ps is None else min_ps[rows]
        mask = None
        if mask_rows is not None:
            mask = torch.as_tensor(mask_rows)
        sampling_info = SamplingBatchInfo(
            vocab_size=logits.shape[-1],
            device=device_type,
            temperatures=torch.where(top_ks == 1, 1.0, 0.7).view(-1, 1),
            top_ks=top_ks,
            top_ps=top_ps,
            min_ps=min_ps,
            sampling_seed=rows.to(torch.int64),
            sampling_mask_batch_indices=mask,
            sampling_support_logprobs_capture_indices=(
                None if mask is None else torch.arange(mask.numel())
            ),
            facts=msgspec.structs.replace(
                SamplingFacts.from_top_ks(
                    int(top_ks.min()),
                    int(top_ks.max()),
                    need_top_p=bool((top_ps < 1).any()),
                    need_min_p=bool((min_ps > 0).any()),
                ),
                seeded=True,
            ),
        )
        output = LogitsProcessorOutput(next_token_logits=logits[rows].clone())
        token_ids = sampler.forward(
            logits_output=output,
            sampling_info=sampling_info,
            return_logprob=False,
            top_logprobs_nums=[0] * rows.numel(),
            token_ids_logprobs=[None] * rows.numel(),
            positions=rows.to(torch.int64),
        )
        return token_ids, output.sampling_mask_output

    def test_deterministic_sampler_token_batch_invariance(self):
        """Under --enable-deterministic-inference a request's sampled token must
        not depend on the other requests in its batch: not on whether another
        one truncates, nor on its row, at a vocabulary size that is not a
        multiple of 4 too; a greedy request takes the argmax next to sampled
        ones, also when its maximum is tied."""
        self._flashinfer_bi_sampler_device()
        sampler = self._deterministic_sampler()
        vocab_size = 49155
        # (top_k, top_p) of five kinds of request: no truncation, top-p, both,
        # top-k, greedy.
        kinds = [(TOP_K_ALL, 1.0), (TOP_K_ALL, 0.9), (50, 0.95), (20, 1.0), (1, 1.0)]
        batch_size = 4 * len(kinds) + 1
        top_ks = [kinds[row % len(kinds)][0] for row in range(batch_size)]
        top_ps = [kinds[row % len(kinds)][1] for row in range(batch_size)]
        generator = torch.Generator(device=device_type).manual_seed(0)
        logits = 4 * torch.randn(batch_size, vocab_size, generator=generator)
        greedy_rows = [row for row in range(batch_size) if top_ks[row] == 1]
        logits[greedy_rows, 7] = logits[greedy_rows, 11] = 100.0

        params = {"top_ks": top_ks, "top_ps": top_ps}
        token_ids, _ = self._sample(sampler, logits, range(batch_size), **params)
        for row in range(batch_size):
            lone_token_ids, _ = self._sample(sampler, logits, [row], **params)
            self.assertEqual(lone_token_ids.item(), token_ids[row].item(), row)
        self.assertEqual(token_ids[greedy_rows].tolist(), [7] * len(greedy_rows))

    def test_deterministic_sampler_stream(self):
        """The draw is keyed by the request's seed and position alone: one row
        of logits gives the same token wherever a (seed, position) repeats, and
        other tokens at other positions and seeds; the tokens follow the
        distribution the request's top-k / top-p keep, ties at the cut kept."""
        from sglang.srt.layers.sampling_deterministic import sample_from_logits
        from sglang.srt.sampling.sampling_batch_info import (
            SamplingBatchInfo,
            SamplingFacts,
        )

        self._flashinfer_bi_sampler_device()
        num_draws, vocab_size = 16384, 512

        def draw(weights, *, top_k, top_p, seeds, positions):
            logits = torch.full((num_draws, vocab_size), -30.0)
            logits[:, : len(weights)] = torch.tensor(weights).log()
            sampling_info = SamplingBatchInfo(
                vocab_size=vocab_size,
                device=device_type,
                top_ks=torch.full((num_draws,), top_k, dtype=torch.int32),
                top_ps=torch.full((num_draws,), top_p),
                sampling_seed=seeds,
                facts=SamplingFacts.from_top_ks(
                    top_k, top_k, need_top_p=top_p < 1, need_min_p=False
                ),
            )
            return sample_from_logits(logits, sampling_info, positions)

        arange = torch.arange(num_draws)
        zeros = torch.zeros(num_draws, dtype=torch.int64)
        with self.subTest(case="key"):
            params = {"top_k": TOP_K_ALL, "top_p": 1.0}
            weights = [1.0] * vocab_size
            by_position = draw(weights, seeds=zeros + 42, positions=arange, **params)
            by_seed = draw(weights, seeds=arange, positions=zeros, **params)
            repeated = draw(weights, seeds=zeros + 42, positions=arange % 64, **params)
            self.assertGreater(by_position.unique().numel(), vocab_size // 2)
            self.assertGreater(by_seed.unique().numel(), vocab_size // 2)
            self.assertTrue(torch.equal(repeated, by_position[arange % 64]))
        cases = {
            # top_k = 3 keeps the two tokens tied at the third weight.
            "top-k tie": ([8.0, 4.0, 2.0, 2.0, 1.0, 1.0], 3, 1.0, [8, 4, 2, 2]),
            # top_p = 0.8 keeps the smallest set that reaches it.
            "top-p": ([8.0, 4.0, 2.0, 1.0, 1.0], TOP_K_ALL, 0.8, [8, 4, 2]),
        }
        for name, (weights, top_k, top_p, kept) in cases.items():
            with self.subTest(case=name):
                token_ids = draw(
                    weights, top_k=top_k, top_p=top_p, seeds=arange, positions=zeros
                )
                counts = torch.bincount(token_ids, minlength=vocab_size).cpu()
                self.assertEqual(int(counts[len(kept) :].sum()), 0)
                for token, weight in enumerate(kept):
                    prob = weight / sum(kept)
                    sigma = math.sqrt(prob * (1 - prob) / num_draws)
                    self.assertLess(abs(counts[token] / num_draws - prob), 4 * sigma)

    def test_deterministic_sampler_uncovered_rows(self):
        """Rows FlashInfer's samplers do not cover (min-p, a sampling mask) keep
        the torch chain's token and mask output, an invalid row (all -inf, a
        NaN) gets a valid token, and neither changes the token of another row of
        the batch."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.sampler import Sampler

        self._flashinfer_bi_sampler_device()
        sampler = self._deterministic_sampler()
        batch_size, vocab_size = 9, 49155
        generator = torch.Generator(device=device_type).manual_seed(0)
        logits = 4 * torch.randn(batch_size, vocab_size, generator=generator)
        logits[5] = float("-inf")
        logits[6, 3] = float("nan")
        params = {"top_ks": [50] * batch_size, "top_ps": [0.95] * batch_size}
        min_ps = torch.zeros(batch_size)
        min_ps[7] = 0.05

        token_ids, mask = self._sample(
            sampler, logits, range(batch_size), min_ps=min_ps, mask_rows=[8], **params
        )
        covered, _ = self._sample(sampler, logits, range(5), **params)
        self.assertEqual(token_ids[:5].tolist(), covered.tolist())
        for row in range(5):
            lone_token_ids, _ = self._sample(sampler, logits, [row], **params)
            self.assertEqual(lone_token_ids.item(), token_ids[row].item(), row)
        self.assertTrue(((token_ids >= 0) & (token_ids < vocab_size)).all())

        with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(False):
            torch_sampler = Sampler()
        torch_token_ids, torch_mask = self._sample(
            torch_sampler,
            logits,
            range(batch_size),
            min_ps=min_ps,
            mask_rows=[8],
            **params,
        )
        self.assertEqual(token_ids[7:].tolist(), torch_token_ids[7:].tolist())
        for name in (
            "token_ids",
            "lengths",
            "selected_logprobs",
            "support_logprobs",
            "statuses",
        ):
            torch.testing.assert_close(
                getattr(mask, name), getattr(torch_mask, name), rtol=0, atol=0
            )
        # The opt-out is the torch chain for every row.
        probs = torch.softmax(logits / 0.7, dim=-1)
        chain_token_ids = torch_sampler._sample_from_probs(
            probs,
            SimpleNamespace(
                sampling_mask_batch_indices=None,
                sampling_seed=torch.arange(batch_size),
                top_ks=torch.full((batch_size,), 50, dtype=torch.int32),
                top_ps=torch.full((batch_size,), 0.95),
                min_ps=min_ps,
                facts=SimpleNamespace(need_min_p=True, max_top_k=50),
            ),
            torch.arange(batch_size),
            False,
        )[0]
        self.assertEqual(torch_token_ids[:5].tolist(), chain_token_ids[:5].tolist())

    def test_deterministic_sampler_warmup_covers_runtime(self):
        """After the sampler's warm-up, no batch size compiles a sampling kernel
        at serving time."""
        self._flashinfer_bi_sampler_device()
        from flashinfer.batch_invariant.sampling import draw_kernel, draw_support_kernel

        sampler = self._deterministic_sampler()
        vocab_size = 32003
        sampler.warmup(vocab_size=vocab_size, device=device_type)
        caches = (draw_kernel._compile_bucket, draw_support_kernel._compile_bucket)
        misses = [cache.cache_info().misses for cache in caches]
        sm_count = torch.cuda.get_device_properties(device_type).multi_processor_count
        for batch_size in (*range(1, sm_count + 3), 1024):
            logits = torch.zeros(batch_size, vocab_size)
            for top_p in (1.0, 0.9):
                self._sample(
                    sampler,
                    logits,
                    range(batch_size),
                    top_ks=[TOP_K_ALL] * batch_size,
                    top_ps=[top_p] * batch_size,
                )
        self.assertEqual([cache.cache_info().misses for cache in caches], misses)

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
